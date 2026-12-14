import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from data import SpeechBank, make_batch
from losses import si_sdr
from models import build_model

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "prepared"
TESTSET = ROOT / "data" / "testset"
RESULTS = ROOT / "results"
RUNS = ["blstm", "convtasnet", "convtasnet_aug"]
SR = 8000


def load_testset():
    with open(TESTSET / "metadata.csv") as f:
        rows = list(csv.DictReader(f))
    mixes, refs = [], []
    for row in rows:
        mix, _ = sf.read(TESTSET / "audio" / f"{row['id']}_mix.wav", dtype="float32")
        s1, _ = sf.read(TESTSET / "audio" / f"{row['id']}_s1.wav", dtype="float32")
        s2, _ = sf.read(TESTSET / "audio" / f"{row['id']}_s2.wav", dtype="float32")
        mixes.append(mix)
        refs.append(np.stack([s1, s2]))
    return rows, np.stack(mixes), np.stack(refs)


def load_valsets():
    bank = SpeechBank(DATA_DIR, "val")
    noise = np.load(DATA_DIR / "val_noise.npy")
    clean = make_batch(np.random.default_rng(1), bank, noise, 300, 0, 0)
    noisy = make_batch(np.random.default_rng(2), bank, noise, 300, 1, 1)
    return {"val_clean": clean, "val_noisy": noisy}


def run_model(run, mixes, batch_size=8):
    state = torch.load(ROOT / "runs" / run / "best.pt", weights_only=False, map_location="cuda")
    model = build_model(state["model_name"]).cuda()
    model.load_state_dict(state["model"])
    model.eval()
    amp = state["args"]["amp"]
    print(f"{run}: best.pt from step {state['step']}")
    outputs = []
    with torch.no_grad():
        for i in range(0, len(mixes), batch_size):
            mix = torch.from_numpy(mixes[i:i + batch_size]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                est = model(mix)
            outputs.append(est.float().cpu().numpy())
    return np.concatenate(outputs)


def oracle_irm(mixes, refs, n_fft=256, hop=64):
    window = torch.hann_window(n_fft)
    mix = torch.from_numpy(mixes)
    spec = torch.stft(mix, n_fft, hop, window=window, return_complex=True)
    mags = [torch.stft(torch.from_numpy(refs[:, i]), n_fft, hop, window=window, return_complex=True).abs() for i in range(2)]
    total = mags[0] + mags[1] + 1e-8
    est = [torch.istft(spec * m / total, n_fft, hop, window=window, length=mixes.shape[-1]) for m in mags]
    return torch.stack(est, dim=1).numpy()


def clip_scores(est, refs, mixes):
    est = torch.from_numpy(est)
    refs = torch.from_numpy(refs)
    mixes = torch.from_numpy(mixes)
    same = (si_sdr(est[:, 0], refs[:, 0]) + si_sdr(est[:, 1], refs[:, 1])) / 2
    swap = (si_sdr(est[:, 0], refs[:, 1]) + si_sdr(est[:, 1], refs[:, 0])) / 2
    separated = torch.maximum(same, swap)
    unprocessed = (si_sdr(mixes, refs[:, 0]) + si_sdr(mixes, refs[:, 1])) / 2
    return separated.numpy(), unprocessed.numpy(), (swap > same).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-audio", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)

    sets = load_valsets()
    test_rows, test_mixes, test_refs = load_testset()
    sets["test"] = (test_mixes, test_refs)
    print(f"test set: {len(test_rows)} mixtures")

    rows = []
    for set_name, (mixes, refs) in sets.items():
        outputs = {"mixture": np.stack([mixes, mixes], axis=1), "oracle_irm": oracle_irm(mixes, refs)}
        for run in RUNS:
            outputs[run] = run_model(run, mixes)
        for system, est in outputs.items():
            separated, unprocessed, swapped = clip_scores(est, refs, mixes)
            print(f"{set_name:10s} {system:15s} SI-SDRi {np.mean(separated - unprocessed):6.2f} dB")
            for k in range(len(mixes)):
                meta = test_rows[k] if set_name == "test" else {}
                rows.append([set_name, meta.get("id", f"{set_name}_{k:04d}"), meta.get("tier", ""), meta.get("gender_pair", ""),
                             meta.get("gap_db", ""), meta.get("room", ""), meta.get("noise", ""), meta.get("snr_db", ""),
                             system, round(float(separated[k]), 3),
                             round(float(unprocessed[k]), 3), round(float(separated[k] - unprocessed[k]), 3)])
                if args.save_audio and set_name == "test" and system != "mixture":
                    out_dir = RESULTS / "audio" / system
                    out_dir.mkdir(parents=True, exist_ok=True)
                    order = [1, 0] if swapped[k] else [0, 1]
                    for i in range(2):
                        sf.write(out_dir / f"{meta['id']}_est{i + 1}.wav", est[k, order[i]].astype(np.float32), SR, subtype="FLOAT")

    with open(RESULTS / "scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["set", "id", "tier", "gender_pair", "gap_db", "room", "noise", "snr_db", "system", "si_sdr", "unprocessed_si_sdr", "si_sdri"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {RESULTS / 'scores.csv'}")


if __name__ == "__main__":
    main()
