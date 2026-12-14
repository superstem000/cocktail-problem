import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import stft
from scipy.stats import wilcoxon

ROOT = Path(__file__).parent
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
TEST_METADATA = ROOT / "data" / "testset" / "metadata.csv"

SYSTEMS = ["blstm", "convtasnet", "convtasnet_aug", "oracle_irm"]
MODELS = ["blstm", "convtasnet", "convtasnet_aug"]
LABELS = {
    "blstm": "BLSTM (baseline)",
    "convtasnet": "Conv-TasNet",
    "convtasnet_aug": "Conv-TasNet + aug",
    "oracle_irm": "Ideal ratio mask (oracle)",
}
COLORS = {"blstm": "#257de0", "convtasnet": "#f47230", "convtasnet_aug": "#00b894", "oracle_irm": "#9a9a9a"}
COMPARISONS = [("convtasnet", "blstm"), ("convtasnet_aug", "convtasnet"), ("convtasnet_aug", "blstm")]
TARGET_DB = 10.0
TEXT = "#333333"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
})


def load_scores():
    with open(RESULTS / "scores.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["si_sdri"] = float(r["si_sdri"])
    return rows


def select(rows, system, **conditions):
    out = {}
    for r in rows:
        if r["system"] == system and all(r[k] == v for k, v in conditions.items()):
            out[r["id"]] = r["si_sdri"]
    return out


def bootstrap_ci(values, rng):
    values = np.array(values)
    means = [np.mean(rng.choice(values, len(values))) for _ in range(2000)]
    return np.mean(values), np.percentile(means, 2.5), np.percentile(means, 97.5)


def cell(values, rng):
    mean, low, high = bootstrap_ci(values, rng)
    return f"{mean:.2f} [{low:.2f}, {high:.2f}]"


def subsets(rows):
    out = [("Val clean", {"set": "val_clean"}), ("Val noisy", {"set": "val_noisy"}), ("Test (all)", {"set": "test"})]
    for tier in sorted(set(r["tier"] for r in rows if r["set"] == "test")):
        out.append((f"Test {tier}", {"set": "test", "tier": tier}))
    return out


def main_table(rows, rng):
    columns = subsets(rows)
    lines = ["| System | " + " | ".join(name for name, _ in columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for system in SYSTEMS:
        values = [cell(list(select(rows, system, **cond).values()), rng) for _, cond in columns]
        lines.append(f"| {LABELS[system]} | " + " | ".join(values) + " |")
    return ("Mean SI-SDRi in dB [95% bootstrap CI]. SI-SDRi is the improvement over the unprocessed mixture, so the mixture itself scores 0.\n\n"
            + "\n".join(lines))


def condition_table(rows, rng):
    test = [r for r in rows if r["set"] == "test"]
    conditions = [("gap 0 dB", lambda r: abs(float(r["gap_db"])) == 0), ("gap 5 dB", lambda r: abs(float(r["gap_db"])) == 5)]
    for pair in sorted(set(r["gender_pair"] for r in test)):
        conditions.append((pair, lambda r, p=pair: r["gender_pair"] == p))
    for room in sorted(set(r["room"] for r in test if r["tier"] == "2_room")):
        conditions.append((f"room {room}", lambda r, x=room: r["tier"] == "2_room" and r["room"] == x))
    for noise in sorted(set(r["noise"] for r in test if r["noise"])):
        conditions.append((noise, lambda r, x=noise: r["noise"] == x))
    lines = ["| System | " + " | ".join(name for name, _ in conditions) + " |", "|---" * (len(conditions) + 1) + "|"]
    for system in SYSTEMS:
        values = [cell([r["si_sdri"] for r in test if r["system"] == system and keep(r)], rng) for _, keep in conditions]
        lines.append(f"| {LABELS[system]} | " + " | ".join(values) + " |")
    return "Test SI-SDRi by condition, dB [95% bootstrap CI]\n\n" + "\n".join(lines)


def snr_table(rows, rng):
    test = [r for r in rows if r["set"] == "test" and r["snr_db"]]
    columns = []
    for tier in sorted(set(r["tier"] for r in test)):
        for snr in sorted(set(float(r["snr_db"]) for r in test if r["tier"] == tier)):
            columns.append((f"{tier} {snr:g} dB", tier, snr))
    lines = ["| System | " + " | ".join(name for name, _, _ in columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for system in SYSTEMS:
        values = [cell([r["si_sdri"] for r in test if r["system"] == system and r["tier"] == tier and float(r["snr_db"]) == snr], rng)
                  for _, tier, snr in columns]
        lines.append(f"| {LABELS[system]} | " + " | ".join(values) + " |")
    return "Test SI-SDRi by noise type and SNR, dB [95% bootstrap CI]\n\n" + "\n".join(lines)


def speaker_table(rows, rng):
    with open(TEST_METADATA) as f:
        speakers_of = {r["id"]: (r["speaker1"], r["speaker2"]) for r in csv.DictReader(f)}
    test = [r for r in rows if r["set"] == "test" and r["tier"] == "1_clean"]
    speakers = sorted(set(name for r in test for name in speakers_of[r["id"]]))
    lines = ["| System | " + " | ".join(speakers) + " |", "|---" * (len(speakers) + 1) + "|"]
    for system in SYSTEMS:
        values = [cell([r["si_sdri"] for r in test if r["system"] == system and name in speakers_of[r["id"]]], rng) for name in speakers]
        lines.append(f"| {LABELS[system]} | " + " | ".join(values) + " |")
    return ("Test 1_clean SI-SDRi by speaker (mean over the clips that include the speaker), dB [95% bootstrap CI]\n\n"
            + "\n".join(lines))


def paired_tests(rows):
    tests = []
    for name, cond in subsets(rows):
        for a, b in COMPARISONS:
            sa, sb = select(rows, a, **cond), select(rows, b, **cond)
            ids = sorted(set(sa) & set(sb))
            diff = np.array([sa[i] - sb[i] for i in ids])
            p = wilcoxon(diff).pvalue
            tests.append([name, a, b, len(ids), float(np.mean(diff)), float(np.mean(diff > 0)), p])
    order = np.argsort([t[-1] for t in tests])
    m = len(tests)
    adjusted = [0.0] * m
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (m - rank) * tests[k][-1]))
        adjusted[k] = running
    for t, p_holm in zip(tests, adjusted):
        t.append(p_holm)
    return tests


def significance_table(rows):
    lines = ["| Subset | Comparison | n | mean difference (dB) | share of clips better | p (Wilcoxon) | p (Holm) |",
             "|---|---|---|---|---|---|---|"]
    for t in paired_tests(rows):
        lines.append(f"| {t[0]} | {LABELS[t[1]]} vs {LABELS[t[2]]} | {t[3]} | {t[4]:+.2f} | {t[5]:.0%} | {t[6]:.1e} | {t[7]:.1e} |")
    return "Paired Wilcoxon signed-rank tests on per-clip SI-SDRi, Holm-corrected across all rows\n\n" + "\n".join(lines)


def target_table(rows):
    lines = [f"| Subset | " + " | ".join(LABELS[m] for m in MODELS) + " |", "|---" * (len(MODELS) + 1) + "|"]
    for name, cond in subsets(rows):
        values = []
        for model in MODELS:
            scores = list(select(rows, model, **cond).values())
            values.append(f"{np.mean(scores):.1f} dB, {np.mean(np.array(scores) >= TARGET_DB):.0%} of clips")
        lines.append(f"| {name} | " + " | ".join(values) + " |")
    return f"Against the {TARGET_DB:.0f} dB target: mean SI-SDRi and share of clips at or above the target\n\n" + "\n".join(lines)


def compute_table():
    lines = ["| Run | Parameters | Batch | Steps | Examples seen | Wall time (min) | ms/step | Best step | Best val clean | Best val noisy |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for run in MODELS:
        s = json.loads((RUNS / run / "summary.json").read_text())
        best = s["best"]
        lines.append(f"| {LABELS[run]} | {s['parameters'] / 1e6:.2f}M | {s['batch']} | {s['steps']} | {s['examples_seen']} | "
                     f"{s['wall_minutes']} | {s['mean_ms_per_step']} | {best['step']} | "
                     f"{best['val_clean_sisdri']} | {best['val_noisy_sisdri']} |")
    return "Training compute per run\n\n" + "\n".join(lines)


def lr_table():
    data = json.loads((RUNS / "lr_search.json").read_text())
    lines = ["| Model | Learning rate | Score (dB) | Status | Chosen |", "|---|---|---|---|---|"]
    for model in ["convtasnet", "blstm"]:
        for t in sorted(data[model]["trials"], key=lambda t: t["lr"]):
            chosen = "yes" if t["lr"] == data[model]["chosen_lr"] else ""
            lines.append(f"| {LABELS[model]} | {t['lr']:.0e} | {t['score']:.2f} | {t['status']} | {chosen} |")
    return "Learning-rate search (2000-step trials, score = best average of clean and noisy val SI-SDRi)\n\n" + "\n".join(lines)


SHORT = {"blstm": "BLSTM", "convtasnet": "Conv-TasNet", "convtasnet_aug": "Conv-TasNet + aug", "oracle_irm": "Oracle mask"}
DATA_NAMES = {"Val clean": "Val clean", "Val noisy": "Val noisy", "Test (all)": "Test all", "Test 1_clean": "Test clean",
              "Test 2_room": "Test room", "Test 3_noise": "Test noise", "Test 4_murmur": "Test murmur"}
KEY_COMPARISONS = [("Val clean", "convtasnet", "blstm"), ("Val clean", "convtasnet_aug", "convtasnet"),
                   ("Val noisy", "convtasnet_aug", "convtasnet"), ("Test 1_clean", "convtasnet", "blstm"),
                   ("Test 1_clean", "convtasnet_aug", "convtasnet"), ("Test 2_room", "convtasnet", "blstm"),
                   ("Test 2_room", "convtasnet_aug", "convtasnet"), ("Test 3_noise", "convtasnet_aug", "convtasnet"),
                   ("Test 4_murmur", "convtasnet_aug", "convtasnet"), ("Test (all)", "convtasnet", "blstm")]
NOISE_NAMES = {"rain": "Rain", "fan": "Fan", "vacuum": "Vacuum", "aircon": "Air conditioner",
               "conference": "Conference", "hall_event": "Event hall", "wedding": "Wedding", "pub": "Pub"}
ROOM_NAMES = {"auditorium": "Auditorium", "chamber": "Council chamber", "church": "Church"}


def table_image(name, title, header, body, note=""):
    folder = RESULTS / "tables"
    folder.mkdir(exist_ok=True)
    lengths = [max([len(header[c]) * 1.2] + [len(str(row[c])) for row in body]) + 2 for c in range(len(header))]
    note_height = 0.35 if note else 0
    height = 0.3 * (len(body) + 1) + note_height
    fig = plt.figure(figsize=(0.085 * sum(lengths), height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    table = ax.table(cellText=body, colLabels=header, cellLoc="center", colWidths=[n / sum(lengths) for n in lengths],
                     bbox=[0, note_height / height, 1, 1 - note_height / height])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.get_text().set_color(TEXT)
        if row == 0:
            cell.set_facecolor("#eeeeee")
            cell.get_text().set_fontweight("bold")
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold")
    if note:
        ax.text(0, 0, note, transform=ax.transAxes, ha="left", va="bottom", color=TEXT, fontsize=8)
    fig.savefig(folder / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def mean_of(rows, system, keep):
    values = [r["si_sdri"] for r in rows if r["system"] == system and keep(r)]
    return f"{np.mean(values):.2f}"


def system_rows(rows, columns):
    body = []
    for system in SYSTEMS:
        body.append([SHORT[system]] + [mean_of(rows, system, keep) for _, keep in columns])
    return body


def report_tables(rows):
    test = [r for r in rows if r["set"] == "test"]

    columns = [("Val clean", lambda r: r["set"] == "val_clean"), ("Val noisy", lambda r: r["set"] == "val_noisy"),
               ("Test clean", lambda r: r["tier"] == "1_clean"), ("Test room", lambda r: r["tier"] == "2_room"),
               ("Test noise", lambda r: r["tier"] == "3_noise"), ("Test murmur", lambda r: r["tier"] == "4_murmur"),
               ("Test all", lambda r: r["set"] == "test")]
    table_image("1_main_results", "Main results", ["Model"] + [name for name, _ in columns], system_rows(rows, columns),
                "Mean SI-SDRi in dB.")

    tests = {(t[0], t[1], t[2]): t for t in paired_tests(rows)}
    body = []
    for subset, a, b in KEY_COMPARISONS:
        t = tests[(subset, a, b)]
        body.append([DATA_NAMES[subset], f"{SHORT[a]} vs {SHORT[b]}", f"{t[4]:+.2f}", f"{t[5]:.0%}", "yes" if t[7] < 0.05 else "no"])
    table_image("2_model_comparisons", "Model comparisons", ["Data", "Comparison", "Difference (dB)", "Clips better", "Significant"],
                body, "Significant: paired Wilcoxon test, p < 0.05 after Holm correction.")

    columns = []
    for tier, label in [("3_noise", "Noise"), ("4_murmur", "Murmur")]:
        for snr in sorted(set(float(r["snr_db"]) for r in test if r["tier"] == tier)):
            columns.append((f"{label} {snr:g} dB", lambda r, t=tier, x=snr: r["tier"] == t and float(r["snr_db"]) == x))
    table_image("3_results_by_snr", "Results by SNR", ["Model"] + [name for name, _ in columns], system_rows(test, columns),
                "Mean SI-SDRi in dB.")

    columns = [("Woman + woman", lambda r: r["gender_pair"] == "FF"), ("Woman + man", lambda r: r["gender_pair"] == "FM"),
               ("Man + man", lambda r: r["gender_pair"] == "MM"), ("Equal loudness", lambda r: abs(float(r["gap_db"])) == 0),
               ("5 dB apart", lambda r: abs(float(r["gap_db"])) == 5)]
    table_image("4_results_by_pairing_and_gap", "Results by speaker pairing and loudness gap",
                ["Model"] + [name for name, _ in columns], system_rows(test, columns), "Mean SI-SDRi in dB over all test tiers.")

    rooms = sorted(set(r["room"] for r in test if r["tier"] == "2_room"))
    columns = [(ROOM_NAMES[x], lambda r, x=x: r["tier"] == "2_room" and r["room"] == x) for x in rooms]
    table_image("5_results_by_room", "Results by room", ["Model"] + [name for name, _ in columns], system_rows(test, columns),
                "Mean SI-SDRi in dB.")

    noises = sorted(set(r["noise"] for r in test if r["tier"] == "3_noise")) + sorted(set(r["noise"] for r in test if r["tier"] == "4_murmur"))
    columns = [(NOISE_NAMES[x], lambda r, x=x: r["noise"] == x) for x in noises]
    table_image("6_results_by_noise_type", "Results by noise type", ["Model"] + [name for name, _ in columns],
                system_rows(test, columns), "Mean SI-SDRi in dB. The first four are environmental noise, the last four crowd murmur.")

    with open(TEST_METADATA) as f:
        speakers_of = {r["id"]: (r["speaker1"], r["speaker2"]) for r in csv.DictReader(f)}
    clean = [r for r in test if r["tier"] == "1_clean"]
    speakers = sorted(set(name for r in clean for name in speakers_of[r["id"]]))
    columns = [(x[2:].replace("_", " ").title(), lambda r, x=x: x in speakers_of[r["id"]]) for x in speakers]
    table_image("7_results_by_speaker", "Results by speaker", ["Model"] + [name for name, _ in columns],
                system_rows(clean, columns), "Mean SI-SDRi in dB on the clean test tier, over the clips that include each speaker.")

    body = []
    for run in MODELS:
        s = json.loads((RUNS / run / "summary.json").read_text())
        body.append([SHORT[run], f"{s['parameters'] / 1e6:.2f}M", str(s["batch"]), f"{s['steps']:,}", f"{s['examples_seen']:,}",
                     f"{s['wall_minutes']:.0f}", f"{s['best']['val_clean_sisdri']:.2f}", f"{s['best']['val_noisy_sisdri']:.2f}"])
    table_image("8_training_runs", "Training runs", ["Model", "Parameters", "Batch", "Steps", "Training mixtures", "Time (min)",
                                                     "Best val clean", "Best val noisy"], body)

    data = json.loads((RUNS / "lr_search.json").read_text())
    models = ["convtasnet", "blstm"]
    scores = {m: {t["lr"]: t["score"] for t in data[m]["trials"]} for m in models}
    body = []
    for lr in sorted(scores["convtasnet"]):
        row = [f"{lr:.0e}".replace("e-0", "e-")]
        for m in models:
            text = f"{scores[m][lr]:.2f}"
            row.append(text + " (chosen)" if lr == data[m]["chosen_lr"] else text)
        body.append(row)
    table_image("9_learning_rate_search", "Learning-rate search", ["Learning rate"] + [SHORT[m] for m in models], body,
                "Best validation score (average of clean and noisy SI-SDRi) within 2,000 steps.")

    found = {}
    model = None
    for line in (RUNS / "check" / "check_output.txt").read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("== blstm"):
            model = "blstm"
        elif line.startswith("== convtasnet"):
            model = "convtasnet"
        elif line.startswith("=="):
            model = None
        match = re.match(r"\[INFO\] batch (\d+): peak ([\d.]+) of [\d.]+ GB, (\d+) ms per step", line)
        if model and match:
            found[(model, int(match.group(1)))] = f"{int(match.group(3)):,} ms, {float(match.group(2)):.1f} GB"
    batches = [4, 8, 16]
    body = [[SHORT[m]] + [found[(m, b)] for b in batches] for m in ["blstm", "convtasnet"]]
    table_image("10_batch_size", "Batch size", ["Model"] + [f"Batch {b}" for b in batches], body,
                "Time per training step and peak GPU memory on a 6 GB GPU.")

    body = []
    for line in (RESULTS / "stft_sweep.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0].isdigit():
            setting = " (BLSTM)" if cells[0] == "32" and cells[1] == "8" else ""
            body.append([f"{cells[0]} ms{setting}", f"{cells[1]} ms", cells[3], cells[4]])
    table_image("11_stft_settings", "STFT settings", ["Window", "Hop", "Oracle, val clean", "Oracle, val noisy"], body,
                "Oracle mask SI-SDRi in dB for each setting.")


def read_log(run):
    with open(RUNS / run / "log.csv") as f:
        return list(csv.DictReader(f))


def plot_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, column, title in [(axes[0], "val_clean_sisdri", "Validation, clean mixtures"),
                              (axes[1], "val_noisy_sisdri", "Validation, reverb + noise")]:
        for run in MODELS:
            log = read_log(run)
            x = [float(r["minutes"]) for r in log]
            y = [float(r[column]) for r in log]
            ax.plot(x, y, color=COLORS[run], linewidth=2, label=LABELS[run])
            ax.annotate(f"{y[-1]:.1f}", (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
        ax.set_title(title, color=TEXT, fontsize=10)
        ax.set_xlabel("Training time (min)")
    axes[0].set_ylabel("SI-SDRi (dB)")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "training_curves.png")
    plt.close(fig)


def plot_lr_search():
    data = json.loads((RUNS / "lr_search.json").read_text())
    models = ["convtasnet", "blstm"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    top = max(t["score"] for m in models for t in data[m]["trials"])
    axes[0].set_ylim(top=top + 0.8)
    for ax, model in zip(axes, models):
        trials = sorted(data[model]["trials"], key=lambda t: t["lr"])
        ax.plot([t["lr"] for t in trials], [t["score"] for t in trials], color=COLORS[model], linewidth=2, marker="o", markersize=7)
        chosen = data[model]["chosen_lr"]
        for t in trials:
            if t["lr"] == chosen:
                ax.annotate(f"chosen {chosen:.0e}\n{t['score']:.2f} dB", (t["lr"], t["score"]), xytext=(0, 12),
                            textcoords="offset points", ha="center", color=TEXT, fontsize=9)
        ax.set_xscale("log")
        ax.set_title(LABELS[model], color=TEXT, fontsize=10)
        ax.set_xlabel("Learning rate")
    axes[0].set_ylabel("Best val SI-SDRi in 2000 steps (dB)")
    fig.tight_layout()
    fig.savefig(RESULTS / "lr_search.png")
    plt.close(fig)


def plot_by_subset(rows, rng):
    columns = subsets(rows)
    width = 0.8 / len(SYSTEMS)
    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(columns)), 4))
    for k, system in enumerate(SYSTEMS):
        means, errors = [], [[], []]
        for _, cond in columns:
            values = list(select(rows, system, **cond).values())
            mean, low, high = bootstrap_ci(values, rng)
            means.append(mean)
            errors[0].append(mean - low)
            errors[1].append(high - mean)
        x = np.arange(len(columns)) + (k - (len(SYSTEMS) - 1) / 2) * width
        ax.bar(x, means, width * 0.9, color=COLORS[system], label=LABELS[system], yerr=errors,
               error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 2})
    ax.axhline(TARGET_DB, color=TEXT, linewidth=1, linestyle="--")
    ax.annotate(f"{TARGET_DB:.0f} dB target", (len(columns) - 0.5, TARGET_DB), xytext=(0, 4), textcoords="offset points",
                ha="right", color=TEXT, fontsize=9)
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels([name for name, _ in columns], rotation=20, ha="right")
    ax.set_ylabel("SI-SDRi (dB), mean with 95% CI")
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "results_by_subset.png")
    plt.close(fig)


def plot_distribution(rows):
    test = [r for r in rows if r["set"] == "test"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    data = [[r["si_sdri"] for r in test if r["system"] == s] for s in SYSTEMS]
    parts = ax.boxplot(data, patch_artist=True, widths=0.5, medianprops={"color": TEXT, "linewidth": 1.5},
                       flierprops={"marker": "o", "markersize": 3, "markeredgecolor": "#999999"})
    for patch, system in zip(parts["boxes"], SYSTEMS):
        patch.set_facecolor(COLORS[system])
        patch.set_edgecolor("white")
    ax.axhline(TARGET_DB, color=TEXT, linewidth=1, linestyle="--")
    ax.set_xticks(range(1, len(SYSTEMS) + 1))
    ax.set_xticklabels([LABELS[s] for s in SYSTEMS], fontsize=9)
    ax.set_ylabel("Per-clip SI-SDRi on test (dB)")
    fig.tight_layout()
    fig.savefig(RESULTS / "test_distribution.png")
    plt.close(fig)


def plot_snr(rows, rng):
    test = [r for r in rows if r["set"] == "test" and r["snr_db"]]
    tiers = sorted(set(r["tier"] for r in test))
    fig, axes = plt.subplots(1, len(tiers), figsize=(5 * len(tiers), 3.8), sharey=True, squeeze=False)
    for ax, tier in zip(axes[0], tiers):
        levels = sorted(set(float(r["snr_db"]) for r in test if r["tier"] == tier))
        for system in SYSTEMS:
            means, lows, highs = [], [], []
            for snr in levels:
                values = [r["si_sdri"] for r in test if r["system"] == system and r["tier"] == tier and float(r["snr_db"]) == snr]
                mean, low, high = bootstrap_ci(values, rng)
                means.append(mean)
                lows.append(low)
                highs.append(high)
            ax.fill_between(levels, lows, highs, color=COLORS[system], alpha=0.15, linewidth=0)
            ax.plot(levels, means, color=COLORS[system], linewidth=2, marker="o", markersize=7, label=LABELS[system])
        ax.set_title(f"Test {tier}", color=TEXT, fontsize=10)
        ax.set_xticks(levels)
        ax.set_xlabel("SNR of noise vs both voices (dB)")
    axes[0][0].set_ylabel("SI-SDRi (dB), mean with 95% CI")
    axes[0][-1].legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "snr_curves.png")
    plt.close(fig)


def plot_tier_examples():
    with open(TEST_METADATA) as f:
        meta = list(csv.DictReader(f))
    picks = [r for r in meta if r["tier"] == "3_noise" and r["gender_pair"] == "FM" and float(r["gap_db"]) == 0 and float(r["snr_db"]) == 10]
    base = picks[0]["base"]
    clip = {r["tier"]: r for r in meta if r["base"] == base}
    panels = [
        (f"Speaker 1 alone ({clip['1_clean']['speaker1']})", f"{clip['1_clean']['id']}_s1"),
        (f"Speaker 2 alone ({clip['1_clean']['speaker2']})", f"{clip['1_clean']['id']}_s2"),
        ("1_clean mixture", f"{clip['1_clean']['id']}_mix"),
        (f"2_room mixture ({clip['2_room']['room']})", f"{clip['2_room']['id']}_mix"),
        (f"3_noise mixture ({clip['3_noise']['noise']}, {float(clip['3_noise']['snr_db']):g} dB SNR)", f"{clip['3_noise']['id']}_mix"),
        (f"4_murmur mixture ({clip['4_murmur']['noise']}, {float(clip['4_murmur']['snr_db']):g} dB SNR)", f"{clip['4_murmur']['id']}_mix"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5), sharex=True, sharey=True)
    for ax, (title, name) in zip(axes.flat, panels):
        x, sr = sf.read(TEST_METADATA.parent / "audio" / f"{name}.wav", dtype="float32")
        freqs, times, z = stft(x, fs=sr, nperseg=256, noverlap=192)
        level = 20 * np.log10(np.abs(z) + 1e-8)
        ax.pcolormesh(times, freqs / 1000, level, vmin=level.max() - 70, vmax=level.max(), cmap="Blues", shading="auto")
        ax.grid(False)
        ax.set_title(title, color=TEXT, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency (kHz)")
    fig.tight_layout()
    fig.savefig(RESULTS / "tier_examples.png")
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    rows = load_scores()
    sections = [main_table(rows, rng), condition_table(rows, rng), snr_table(rows, rng), speaker_table(rows, rng), significance_table(rows), target_table(rows),
                compute_table(), lr_table(),
                "STFT settings: ideal-ratio-mask upper bound on validation (BLSTM uses 32 ms / 8 ms)\n\n" + (RESULTS / "stft_sweep.md").read_text()]
    report = "\n\n".join(sections)
    (RESULTS / "tables.md").write_text(report + "\n")
    print(report)
    report_tables(rows)

    plot_training_curves()
    plot_lr_search()
    plot_by_subset(rows, rng)
    plot_distribution(rows)
    plot_snr(rows, rng)
    plot_tier_examples()
    print(f"\nwrote tables.md, table images in tables/ and figures to {RESULTS}")


if __name__ == "__main__":
    main()
