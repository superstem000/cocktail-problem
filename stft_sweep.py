from pathlib import Path

import numpy as np

from evaluate import clip_scores, load_valsets, oracle_irm

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
SETTINGS = [(128, 32), (256, 64), (512, 128), (1024, 256), (256, 128), (512, 256)]


def main():
    RESULTS.mkdir(exist_ok=True)
    sets = load_valsets()
    lines = ["| window (ms) | hop (ms) | frames per 4 s | ideal mask SI-SDRi clean | ideal mask SI-SDRi noisy |",
             "|---|---|---|---|---|"]
    for n_fft, hop in SETTINGS:
        values = []
        for name in ["val_clean", "val_noisy"]:
            mixes, refs = sets[name]
            separated, unprocessed, _ = clip_scores(oracle_irm(mixes, refs, n_fft, hop), refs, mixes)
            values.append(np.mean(separated - unprocessed))
        frames = 4 * 8000 // hop + 1
        line = f"| {n_fft / 8:.0f} | {hop / 8:.0f} | {frames} | {values[0]:.2f} | {values[1]:.2f} |"
        lines.append(line)
        print(line)
    (RESULTS / "stft_sweep.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {RESULTS / 'stft_sweep.md'}")


if __name__ == "__main__":
    main()
