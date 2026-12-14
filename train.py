import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from data import BatchLoader, SpeechBank, make_batch
from losses import pit_si_sdr, si_sdr
from models import build_model

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "prepared"


def validate(model, mixes, refs, batch_size, amp):
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(mixes), batch_size):
            mix = torch.from_numpy(mixes[i:i + batch_size]).cuda()
            ref = torch.from_numpy(refs[i:i + batch_size]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                est = model(mix)
            separated = pit_si_sdr(est.float(), ref)
            unprocessed = (si_sdr(mix, ref[:, 0]) + si_sdr(mix, ref[:, 1])) / 2
            scores.append((separated - unprocessed).cpu())
    model.train()
    return torch.cat(scores).mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["blstm", "convtasnet"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--stop-at", type=int, default=None)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--abort-on-divergence", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    log_path = run_dir / "log.csv"

    train_bank = SpeechBank(DATA_DIR, "train")
    val_bank = SpeechBank(DATA_DIR, "val")
    train_noise = np.load(DATA_DIR / "train_noise.npy")
    val_noise = np.load(DATA_DIR / "val_noise.npy")

    val_clean = make_batch(np.random.default_rng(1), val_bank, val_noise, 300, 0, 0)
    val_noisy = make_batch(np.random.default_rng(2), val_bank, val_noise, 300, 1, 1)
    augment_prob = 0.5 if args.augment else 0.0

    torch.manual_seed(args.seed)
    model = build_model(args.model).cuda()
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {parameters / 1e6:.2f}M parameters")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    step = 0
    epoch = 0
    elapsed = 0.0
    best = -1e9
    best_row = None
    resumed = args.resume and last_path.exists()
    if resumed:
        state = torch.load(last_path, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        epoch = state["epoch"]
        elapsed = state["minutes"]
        best = state["best"]
        best_row = state.get("best_row")
        print(f"resumed from step {step}")
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "step", "minutes", "ms_per_step", "train_sisdr",
                                    "val_clean_sisdri", "val_noisy_sisdri", "lr", "peak_gb"])

    config = {
        "args": vars(args),
        "parameters": parameters,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "train_hours": round(len(train_bank.audio) / 8000 / 3600, 1),
        "train_speakers": len(train_bank.speaker_ids),
        "val_speakers": len(val_bank.speaker_ids),
        "val_mixtures": {"clean": len(val_clean[0]), "noisy": len(val_noisy[0])},
        "started": datetime.now().isoformat(timespec="seconds"),
        "resumed": resumed,
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    rng = np.random.default_rng(args.seed + step)
    loader = BatchLoader(rng, train_bank, train_noise, args.batch, augment_prob, augment_prob)
    start = time.time() - elapsed * 60
    end = args.stop_at if args.stop_at else args.steps
    diverged = False

    while step < end and not diverged:
        epoch_start = time.time()
        epoch_steps = 0
        train_scores = []
        while epoch_steps < args.steps_per_epoch and step < end:
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
            for group in optimizer.param_groups:
                group["lr"] = lr

            mix, ref = loader.next()
            mix = torch.from_numpy(mix).cuda()
            ref = torch.from_numpy(ref).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                est = model(mix)
            loss = -pit_si_sdr(est.float(), ref).mean()

            step += 1
            epoch_steps += 1
            if not torch.isfinite(loss):
                print(f"step {step}: non-finite loss")
                if args.abort_on_divergence:
                    diverged = True
                    break
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_scores.append(-loss.item())

        ms_per_step = (time.time() - epoch_start) / epoch_steps * 1000
        epoch += 1
        val_clean_score = validate(model, val_clean[0], val_clean[1], args.batch, args.amp)
        val_noisy_score = validate(model, val_noisy[0], val_noisy[1], args.batch, args.amp)
        score = (val_clean_score + val_noisy_score) / 2
        if args.abort_on_divergence and (math.isnan(score) or score < best - 1.0):
            diverged = True
        minutes = (time.time() - start) / 60
        peak_gb = torch.cuda.max_memory_allocated() / 1e9

        row = [epoch, step, round(minutes, 1), round(ms_per_step), round(float(np.mean(train_scores)), 2),
               round(val_clean_score, 2), round(val_noisy_score, 2), f"{lr:.2e}", round(peak_gb, 2)]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"epoch {epoch} | step {step}/{args.steps} | {minutes:.1f} min | {ms_per_step:.0f} ms/step | "
              f"train {row[4]} dB | val clean {row[5]} dB | val noisy {row[6]} dB | lr {lr:.1e} | peak {row[8]} GB")

        is_best = score > best
        if is_best:
            best = score
            best_row = {"epoch": epoch, "step": step, "minutes": round(minutes, 1),
                        "val_clean_sisdri": round(val_clean_score, 2), "val_noisy_sisdri": round(val_noisy_score, 2)}
        state = {
            "model_name": args.model,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "epoch": epoch,
            "minutes": minutes,
            "best": best,
            "best_row": best_row,
            "args": vars(args),
        }
        torch.save(state, last_path)
        if is_best:
            torch.save(state, best_path)
        if diverged:
            print("diverged: stopping this run")

    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    summary = {
        "model": args.model,
        "name": args.name,
        "parameters": parameters,
        "steps": step,
        "batch": args.batch,
        "examples_seen": step * args.batch,
        "wall_minutes": round((time.time() - start) / 60, 1),
        "mean_ms_per_step": round(float(np.mean([float(r["ms_per_step"]) for r in rows]))) if rows else None,
        "diverged": diverged,
        "best": best_row,
        "final": {"epoch": epoch, "val_clean_sisdri": round(val_clean_score, 2), "val_noisy_sisdri": round(val_noisy_score, 2)},
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"done: {step} steps in {summary['wall_minutes']} min, best: {best_row}")


if __name__ == "__main__":
    main()
