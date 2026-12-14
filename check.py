import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from data import SEGMENT, SR, SpeechBank, make_batch, make_mixture, rms
from losses import pit_si_sdr, si_sdr
from models import build_model
from train import validate

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "prepared"
OUT_DIR = ROOT / "runs" / "check"
BUDGET_MINUTES = 110
PLANNED_RUNS = [("blstm", False, False, 16), ("convtasnet", True, False, 4), ("convtasnet", True, True, 4)]
STEPS_PER_EPOCH = 1000
failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


def db(x):
    return 20 * np.log10(x + 1e-10)


def check_data():
    print("\n== data files ==")
    banks = {}
    for split in ["train", "val"]:
        bank = SpeechBank(DATA_DIR, split)
        banks[split] = bank
        print(f"{split}: {len(bank.audio) / SR / 3600:.1f} hours, {len(bank.speaker_ids)} speakers, {len(bank.starts)} utterances")
        check(f"{split}: utterances fit inside the audio file", bool(np.all(bank.starts + bank.lengths <= len(bank.audio))))
        check(f"{split}: every utterance is at least 4 s", bool(np.all(bank.lengths >= SEGMENT)))
        levels = []
        for u in range(0, len(bank.starts), max(1, len(bank.starts) // 200)):
            x = bank.audio[bank.starts[u]:bank.starts[u] + bank.lengths[u]].astype(np.float32) / 32768
            levels.append(db(rms(x)))
        check(f"{split}: utterance levels are reasonable", -50 < min(levels) and max(levels) < -5,
              f"({min(levels):.1f} to {max(levels):.1f} dBFS, median {np.median(levels):.1f})")

    shared = set(banks["train"].speaker_ids) & set(banks["val"].speaker_ids)
    check("train and val speakers are disjoint", len(shared) == 0, f"({len(shared)} shared)")

    train_noise = np.load(DATA_DIR / "train_noise.npy")
    val_noise = np.load(DATA_DIR / "val_noise.npy")
    print(f"noise: train {train_noise.shape}, val {val_noise.shape}")
    envs = sorted(d.name for d in (ROOT / "data" / "DEMAND").iterdir() if (d / "ch01.wav").exists())
    print(f"noise environments: {', '.join(envs)}")
    check("noise: same environments in train and val", train_noise.shape[0] == val_noise.shape[0])
    check("noise: all values finite", bool(np.isfinite(train_noise).all() and np.isfinite(val_noise).all()))
    noise_levels = [db(rms(n)) for n in val_noise]
    check("noise: no silent environment", min(noise_levels) > -70, f"({min(noise_levels):.1f} to {max(noise_levels):.1f} dBFS)")
    return banks["train"], banks["val"], train_noise, val_noise


def check_mixtures(bank, noise):
    print("\n== mixtures ==")
    rng = np.random.default_rng(0)
    levels, peaks, gaps, residuals, unprocessed = [], [], [], [], []
    for _ in range(200):
        mix, ref = make_mixture(rng, bank, noise, SEGMENT, 0, 0)
        levels.append(db(rms(mix)))
        peaks.append(np.abs(mix).max())
        gaps.append(db(rms(ref[0])) - db(rms(ref[1])))
        residuals.append(np.abs(mix - ref.sum(axis=0)).max())
        unprocessed.append(si_sdr(torch.from_numpy(mix)[None].repeat(2, 1), torch.from_numpy(ref)).mean().item())
    check("shapes and dtypes", mix.shape == (SEGMENT,) and ref.shape == (2, SEGMENT) and mix.dtype == np.float32 and ref.dtype == np.float32)
    check("clean mixture equals the sum of its targets", max(residuals) < 1e-5, f"(max error {max(residuals):.1e})")
    check("mixture level within -35..-15 dBFS", min(levels) > -35.5 and max(levels) < -14.5, f"({min(levels):.1f} to {max(levels):.1f})")
    check("peaks stay below 1", max(peaks) <= 0.9901, f"(max {max(peaks):.3f})")
    check("speaker gap within -5..5 dB", min(gaps) > -5.1 and max(gaps) < 5.1, f"({min(gaps):.1f} to {max(gaps):.1f})")
    print(f"[INFO] unprocessed SI-SDR of clean mixtures: mean {np.mean(unprocessed):.1f} dB (expected near 0)")

    snrs, finite = [], True
    for _ in range(200):
        mix, ref = make_mixture(rng, bank, noise, SEGMENT, 1, 1)
        speech = ref.sum(axis=0)
        snrs.append(db(rms(speech)) - db(rms(mix - speech)))
        finite = finite and bool(np.isfinite(mix).all() and np.isfinite(ref).all())
    check("noisy mixtures are finite", finite)
    check("noise SNR within 5..20 dB", min(snrs) > 4.9 and max(snrs) < 20.1, f"({min(snrs):.1f} to {max(snrs):.1f})")

    a = make_mixture(np.random.default_rng(5), bank, noise, SEGMENT, 1, 1)
    b = make_mixture(np.random.default_rng(5), bank, noise, SEGMENT, 1, 1)
    check("same seed gives the same mixture", np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for k in range(3):
        for kind, prob in [("clean", 0), ("noisy", 1)]:
            mix, ref = make_mixture(rng, bank, noise, SEGMENT, prob, prob)
            sf.write(OUT_DIR / f"example{k}_{kind}_mix.wav", mix, SR)
            sf.write(OUT_DIR / f"example{k}_{kind}_s1.wav", ref[0], SR)
            sf.write(OUT_DIR / f"example{k}_{kind}_s2.wav", ref[1], SR)
    print(f"[INFO] example wavs written to {OUT_DIR} - listen to a few")

    times = {}
    for kind, prob in [("clean", 0), ("augmented", 0.5)]:
        start = time.time()
        for _ in range(20):
            make_batch(rng, bank, noise, 4, prob, prob)
        times[kind] = (time.time() - start) / 20
        print(f"[INFO] building one batch of 4 ({kind}): {times[kind] * 1000:.0f} ms")
    return times


def check_losses():
    print("\n== losses ==")
    torch.manual_seed(0)
    ref = torch.randn(4, 2, SEGMENT)
    noise = torch.randn(4, 2, SEGMENT)
    check("identical signals score very high", si_sdr(ref[:, 0], ref[:, 0]).min().item() > 60)
    est = ref[:, 0] + 0.1 * noise[:, 0]
    diff = (si_sdr(est, ref[:, 0]) - si_sdr(0.3 * est, ref[:, 0])).abs().max().item()
    check("score does not depend on volume", diff < 0.01, f"(difference {diff:.4f} dB)")
    swapped = pit_si_sdr(ref.flip(1), ref).min().item()
    check("swapped outputs still count as correct", swapped > 60, f"({swapped:.1f} dB)")
    value = pit_si_sdr(ref + 0.5 * noise, ref).mean().item()
    check("noise at -6 dB gives about 6 dB", abs(value - 6.02) < 0.3, f"({value:.2f} dB)")


def check_oracle(bank, noise):
    print("\n== ideal mask upper bound for the BLSTM's STFT ==")
    model = build_model("blstm")
    n_fft, hop = model.n_fft, model.hop
    window = torch.hann_window(n_fft)
    for kind, prob, seed in [("clean", 0, 1), ("noisy", 1, 2)]:
        mixes, refs = make_batch(np.random.default_rng(seed), bank, noise, 50, prob, prob)
        mix = torch.from_numpy(mixes)
        ref = torch.from_numpy(refs)
        spec = torch.stft(mix, n_fft, hop, window=window, return_complex=True)
        mags = [torch.stft(ref[:, i], n_fft, hop, window=window, return_complex=True).abs() for i in range(2)]
        total = mags[0] + mags[1] + 1e-8
        est = torch.stack([torch.istft(spec * m / total, n_fft, hop, window=window, length=SEGMENT) for m in mags], dim=1)
        unprocessed = (si_sdr(mix, ref[:, 0]) + si_sdr(mix, ref[:, 1])) / 2
        gain = (pit_si_sdr(est, ref) - unprocessed).mean().item()
        print(f"[INFO] ideal mask SI-SDRi on {kind} val mixtures: {gain:.1f} dB")
        if kind == "clean":
            check("STFT settings allow good separation (ideal mask > 10 dB)", gain > 10)


def run_step(model, optimizer, mix, ref, amp):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        est = model(mix)
    loss = -pit_si_sdr(est.float(), ref).mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    return -loss.item()


def check_model(name, amp, bank, noise):
    print(f"\n== {name} (amp={amp}) ==")
    torch.manual_seed(0)
    model = build_model(name).cuda()
    print(f"[INFO] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")

    for length in [SEGMENT, 12345, 10 * SR]:
        x = 0.05 * torch.randn(2, length).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            y = model(x)
        check(f"output shape for {length} samples", tuple(y.shape) == (2, 2, length), f"(got {tuple(y.shape)})")
        check(f"output finite for {length} samples", bool(torch.isfinite(y).all()))

    mixes, refs = make_batch(np.random.default_rng(3), bank, noise, 4, 0, 0)
    mix = torch.from_numpy(mixes).cuda()
    ref = torch.from_numpy(refs).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        est = model(mix)
    loss = -pit_si_sdr(est.float(), ref).mean()
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    check("every parameter gets a gradient", not missing, f"{missing[:3]}")
    check("all gradients finite", not bad, f"{bad[:3]}")

    path = OUT_DIR / f"{name}_roundtrip.pt"
    torch.save(model.state_dict(), path)
    copy = build_model(name).cuda()
    copy.load_state_dict(torch.load(path))
    with torch.no_grad():
        same = torch.allclose(model(mix), copy(mix), atol=1e-5)
    check("checkpoint save/load gives identical outputs", same)

    print("[INFO] overfitting one batch for 300 steps...")
    torch.manual_seed(0)
    model = build_model(name).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    with torch.no_grad():
        unprocessed = ((si_sdr(mix, ref[:, 0]) + si_sdr(mix, ref[:, 1])) / 2).mean().item()
    scores = [run_step(model, optimizer, mix, ref, amp) for _ in range(300)]
    print(f"[INFO] unprocessed {unprocessed:.1f} dB, step 1 {scores[0]:.1f} dB, step 100 {scores[99]:.1f} dB, step 300 {scores[-1]:.1f} dB")
    check("model can overfit one batch (+5 dB over unprocessed)", scores[-1] > unprocessed + 5)

    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    step_times = {}
    for batch in [4, 8, 16]:
        model = None
        optimizer = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        mixes, refs = make_batch(np.random.default_rng(4), bank, noise, batch, 0, 0)
        mix = torch.from_numpy(mixes).cuda()
        ref = torch.from_numpy(refs).cuda()
        try:
            model = build_model(name).cuda()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            for step in range(25):
                if step == 5:
                    torch.cuda.synchronize()
                    start = time.time()
                run_step(model, optimizer, mix, ref, amp)
            torch.cuda.synchronize()
            step_times[batch] = (time.time() - start) / 20
            peak = torch.cuda.max_memory_allocated() / 1e9
            warning = "  <- close to the limit, may spill to slow shared memory" if peak > 0.8 * total_gb else ""
            print(f"[INFO] batch {batch}: peak {peak:.2f} of {total_gb:.1f} GB, {step_times[batch] * 1000:.0f} ms per step{warning}")
        except torch.cuda.OutOfMemoryError:
            print(f"[INFO] batch {batch}: out of memory")
            break
    model = None
    optimizer = None
    torch.cuda.empty_cache()
    return step_times


def check_budget(model_times, batch_times, val_bank, val_noise):
    print(f"\n== steps that fit in {BUDGET_MINUTES} min ==")
    val_mixes, val_refs = make_batch(np.random.default_rng(1), val_bank, val_noise, 300, 0, 0)
    for name, amp, augment, batch in PLANNED_RUNS:
        model = build_model(name).cuda()
        start = time.time()
        validate(model, val_mixes, val_refs, batch, amp)
        val_seconds = 2 * (time.time() - start)

        kind = "augmented" if augment else "clean"
        step_seconds = model_times[name][batch] + batch_times[kind] * batch / 4
        steps = BUDGET_MINUTES * 60 / (step_seconds + val_seconds / STEPS_PER_EPOCH)
        print(f"[INFO] {name} batch {batch} {kind}: {step_seconds * 1000:.0f} ms per step, "
              f"validation {val_seconds:.0f}s per epoch, about {steps / 1000:.1f}k steps")


def main():
    train_bank, val_bank, train_noise, val_noise = check_data()
    batch_times = check_mixtures(train_bank, train_noise)
    check_losses()
    check_oracle(val_bank, val_noise)
    model_times = {}
    model_times["blstm"] = check_model("blstm", False, train_bank, train_noise)
    model_times["convtasnet"] = check_model("convtasnet", True, train_bank, train_noise)
    check_budget(model_times, batch_times, val_bank, val_noise)

    print("\n== summary ==")
    if failures:
        print(f"{len(failures)} checks failed:")
        for name in failures:
            print(" -", name)
    else:
        print("all checks passed")


if __name__ == "__main__":
    main()
