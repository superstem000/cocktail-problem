import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
RUNS = ROOT / "runs"
TRIAL_STEPS = 2000
NEW_TRIALS = 6
DIVERGE_DROP = 1.0
SAFETY_DB = 0.2

MODELS = {
    "convtasnet": {"steps": 29000, "batch": 4, "extra": ["--amp"]},
    "blstm": {"steps": 26000, "batch": 16, "extra": []},
}


def lr_at(i):
    value = 1e-3 * 10 ** (i // 2) * (3 if i % 2 else 1)
    return float(f"{value:.0e}")


def lr_name(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


def train(name, model, lr, stop_at=None, augment=False, resume=False, abort=False):
    config = MODELS[model]
    command = [sys.executable, "train.py", "--model", model, "--name", name,
               "--steps", str(config["steps"]), "--batch", str(config["batch"]), "--lr", str(lr)] + config["extra"]
    if stop_at:
        command += ["--stop-at", str(stop_at), "--steps-per-epoch", "250"]
    if augment:
        command += ["--augment"]
    if resume:
        command += ["--resume"]
    if abort:
        command += ["--abort-on-divergence"]
    print("\n>>>", " ".join(command[1:]), flush=True)
    subprocess.run(command, cwd=ROOT)


def trial_result(run_dir):
    log_path = run_dir / "log.csv"
    if not log_path.exists():
        return -math.inf, "missing"
    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    scores = [(float(r["val_clean_sisdri"]) + float(r["val_noisy_sisdri"])) / 2 for r in rows]
    if not scores or any(math.isnan(x) for x in scores):
        return -math.inf, "diverged"
    if scores[-1] < max(scores) - DIVERGE_DROP:
        return -math.inf, "diverged"
    return max(scores), "ok"


def trial_dir(model, i):
    if i == 0:
        return RUNS / f"pilot_{model}"
    return RUNS / f"lr_{model}_{lr_name(lr_at(i))}"


def run_trial(model, i, tested, results):
    run_dir = trial_dir(model, i)
    if i != 0 and not (run_dir / "summary.json").exists():
        train(run_dir.name, model, lr_at(i), stop_at=TRIAL_STEPS, abort=True)
    score, status = trial_result(run_dir)
    tested[i] = (score, status)
    results[model]["trials"].append({"lr": lr_at(i), "run": run_dir.name,
                                     "score": None if score == -math.inf else round(score, 2), "status": status})
    save(results)
    print(f"[lr search] {model} lr {lr_name(lr_at(i))}: {score:.2f} dB ({status})", flush=True)


def best_index(tested):
    return max(tested, key=lambda i: tested[i][0])


def search(model, results):
    results[model] = {"trials": []}
    tested = {}
    run_trial(model, 0, tested, results)
    new = 0

    run_trial(model, 1, tested, results)
    new += 1
    if tested[1][0] > tested[0][0]:
        direction, i = 1, 2
    else:
        direction, i = -1, -1
    while new < NEW_TRIALS:
        peak = best_index(tested)
        run_trial(model, i, tested, results)
        new += 1
        if tested[i][0] > tested[peak][0]:
            i += direction
        else:
            break

    while new < NEW_TRIALS:
        peak = best_index(tested)
        below = sum(1 for k in tested if k < peak)
        above = sum(1 for k in tested if k > peak)
        top_diverged = tested[max(tested)][1] != "ok"
        if below <= above or top_diverged:
            i = min(tested) - 1
        else:
            i = max(tested) + 1
        run_trial(model, i, tested, results)
        new += 1

    peak = best_index(tested)
    chosen = peak
    upper, lower = peak + 1, peak - 1
    if (upper in tested and tested[upper][1] != "ok" and lower in tested and tested[lower][1] == "ok"
            and tested[lower][0] >= tested[peak][0] - SAFETY_DB):
        chosen = lower
    results[model]["peak_lr"] = lr_at(peak)
    results[model]["chosen_lr"] = lr_at(chosen)
    results[model]["chosen_run"] = trial_dir(model, chosen).name
    results[model]["safety_rule_applied"] = chosen != peak
    save(results)
    print(f"[lr search] {model}: peak {lr_name(lr_at(peak))}, chosen {lr_name(lr_at(chosen))}", flush=True)
    return lr_at(chosen), trial_dir(model, chosen)


def final_run(name, model, lr, start_from=None, augment=False):
    run_dir = RUNS / name
    if (run_dir / "summary.json").exists():
        print(f"[final] {name} already finished, skipping", flush=True)
        return
    if not run_dir.exists() and start_from:
        shutil.copytree(start_from, run_dir)
        (run_dir / "summary.json").unlink(missing_ok=True)
    train(name, model, lr, augment=augment, resume=True)


def save(results):
    with open(RUNS / "lr_search.json", "w") as f:
        json.dump(results, f, indent=2)


def main():
    RUNS.mkdir(exist_ok=True)
    results = {
        "grid": "half-decade steps from 1e-3 (1e-3, 3e-3, 1e-2, ...)",
        "trial_steps": TRIAL_STEPS,
        "new_trials_per_model": NEW_TRIALS,
        "score": "best average of clean and noisy val SI-SDRi during the trial",
        "diverged": f"NaN, or last epoch more than {DIVERGE_DROP} dB below the trial's best",
        "safety_rule": f"if the peak's next-higher lr diverged and the next-lower lr is within {SAFETY_DB} dB, choose the lower",
    }

    lr, start = search("convtasnet", results)
    final_run("convtasnet", "convtasnet", lr, start_from=start)
    blstm_lr, blstm_start = search("blstm", results)
    final_run("blstm", "blstm", blstm_lr, start_from=blstm_start)
    final_run("convtasnet_aug", "convtasnet", lr, augment=True)
    print("\nall runs finished", flush=True)


if __name__ == "__main__":
    main()
