import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = DATA / "prepared"
SR = 8000
MIN_LENGTH = 4 * SR
VAL_NOISE_SECONDS = 60


def resample(x, sr):
    g = gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g)


def prep_noise():
    tracks = []
    for env in sorted(p for p in (DATA / "DEMAND").iterdir() if p.is_dir()):
        path = env / "ch01.wav"
        if not path.exists():
            continue
        x, sr = sf.read(path, dtype="float32")
        if x.ndim > 1:
            x = x[:, 0]
        tracks.append(resample(x, sr))
        print("noise:", env.name)

    length = min(len(t) for t in tracks)
    tracks = np.stack([t[:length] for t in tracks]).astype(np.float32)
    cut = length - VAL_NOISE_SECONDS * SR
    np.save(OUT / "train_noise.npy", tracks[:, :cut])
    np.save(OUT / "val_noise.npy", tracks[:, cut:])
    print(f"noise: {len(tracks)} environments, {cut / SR:.0f}s train + {VAL_NOISE_SECONDS}s val each")


def prep_speech(split_dir, name):
    files = sorted((DATA / "LibriSpeech" / split_dir).rglob("*.flac"))
    print(f"{name}: {len(files)} files")
    starts, lengths, speakers = [], [], []
    pos = 0
    start_time = time.time()
    with open(OUT / f"{name}_audio.bin", "wb") as out:
        for i, f in enumerate(files):
            if i % 1000 == 0:
                print(f"{name}: {i}/{len(files)} files, {time.time() - start_time:.0f}s")
            x, sr = sf.read(f, dtype="float32")
            y = np.clip(resample(x, sr), -1, 1)
            if len(y) < MIN_LENGTH:
                continue
            out.write(np.round(y * 32767).astype(np.int16).tobytes())
            starts.append(pos)
            lengths.append(len(y))
            speakers.append(int(f.parent.parent.name))
            pos += len(y)

    np.save(OUT / f"{name}_starts.npy", np.array(starts, dtype=np.int64))
    np.save(OUT / f"{name}_lengths.npy", np.array(lengths, dtype=np.int64))
    np.save(OUT / f"{name}_speakers.npy", np.array(speakers, dtype=np.int64))
    print(f"{name}: kept {len(starts)} utterances, {pos / SR / 3600:.1f} hours, {len(set(speakers))} speakers")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    prep_noise()
    prep_speech("dev-clean", "val")
    prep_speech("train-clean-100", "train")
