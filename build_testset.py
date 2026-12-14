import csv
import itertools
import shutil
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

ROOT = Path(__file__).parent
SOURCES = ROOT / "data" / "test_sources"
OUT = ROOT / "data" / "testset"
SR = 8000
SEGMENT = 4 * SR
FRAME = 400
LEVEL_DB = -25
SNR_LEVELS = [5, 10, 15, 20]
SKIP_SECONDS = 30
PER_PAIR = 4


def rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-10)


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    g = gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def speech_starts(x):
    frames = len(x) // FRAME
    energy = 10 * np.log10(np.mean(x[:frames * FRAME].reshape(frames, FRAME) ** 2, axis=1) + 1e-10)
    active = energy > np.percentile(energy, 95) - 30
    per_chunk = SEGMENT // FRAME
    starts = []
    for start in range(SKIP_SECONDS * SR // FRAME, frames - per_chunk + 1, per_chunk):
        if active[start:start + per_chunk].mean() >= 0.8:
            starts.append(start * FRAME)
    return starts


def load_rooms():
    rooms = {}
    for path in sorted((SOURCES / "rir").glob("*.wav")):
        room = path.stem.rsplit("_pos", 1)[0]
        rir = load(path)
        rir = rir[np.argmax(np.abs(rir)):]
        rooms.setdefault(room, []).append(rir)
    for room, rirs in rooms.items():
        assert len(rirs) >= 2, f"room {room} needs two positions"
        print(f"room {room}: {len(rirs)} positions, {len(rirs[0]) / SR:.1f} s")
    return rooms


def load_noises(category):
    noises = {}
    for path in sorted((SOURCES / category).glob("*.wav")):
        noises[path.stem] = load(path)
        print(f"{category} {path.stem}: {len(noises[path.stem]) / SR:.0f} s")
    return noises


def dry(x, start):
    return x[start:start + SEGMENT]


def reverberant(x, start, rir):
    first = max(0, start - len(rir))
    piece = x[first:start + SEGMENT]
    wet = fftconvolve(piece, rir)[:len(piece)]
    return wet[-SEGMENT:]


def make_clip(a, b, gap_db, noise=None, snr_db=None):
    b = b * rms(a) / rms(b) * 10 ** (-gap_db / 20)
    mix = a + b
    if noise is not None:
        mix = mix + noise * rms(a + b) / rms(noise) * 10 ** (-snr_db / 20)
    scale = 10 ** (LEVEL_DB / 20) / rms(mix)
    peak = np.max(np.abs(mix)) * scale
    if peak > 0.99:
        scale = scale * 0.99 / peak
    return mix * scale, a * scale, b * scale


def crop(rng, noise):
    start = rng.integers(0, len(noise) - SEGMENT)
    return noise[start:start + SEGMENT]


def write_clip(clip_id, mix, s1, s2):
    sf.write(OUT / "audio" / f"{clip_id}_mix.wav", mix.astype(np.float32), SR, subtype="FLOAT")
    sf.write(OUT / "audio" / f"{clip_id}_s1.wav", s1.astype(np.float32), SR, subtype="FLOAT")
    sf.write(OUT / "audio" / f"{clip_id}_s2.wav", s2.astype(np.float32), SR, subtype="FLOAT")


def main():
    rng = np.random.default_rng(0)
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "audio").mkdir(parents=True)

    speakers = {}
    speaker_rows = []
    for path in sorted((SOURCES / "speech").glob("*.wav")):
        x = load(path)
        starts = speech_starts(x)
        name = path.stem
        speakers[name] = {"audio": x, "gender": name[0].upper(), "starts": starts, "order": list(rng.permutation(len(starts)))}
        speaker_rows.append([name, name[0].upper(), round(len(x) / SR, 1), len(starts)])
        print(f"speech {name}: {len(x) / SR:.0f} s of audio, {len(starts)} usable 4 s chunks")
    rooms = load_rooms()
    noises = load_noises("noise")
    murmurs = load_noises("murmur")
    room_names = sorted(rooms)
    noise_names = sorted(noises)
    murmur_names = sorted(murmurs)

    rows = []
    base = 0
    for pair_index, (name1, name2) in enumerate(itertools.combinations(sorted(speakers), 2)):
        for gap in [0, 5]:
            for k in range(PER_PAIR):
                gap_db = gap if k % 2 == 0 else -gap
                starts = []
                for name in (name1, name2):
                    speaker = speakers[name]
                    if not speaker["order"]:
                        print(f"warning: {name} ran out of chunks, reusing")
                        speaker["order"] = list(rng.permutation(len(speaker["starts"])))
                    starts.append(speaker["starts"][speaker["order"].pop()])
                x1 = speakers[name1]["audio"]
                x2 = speakers[name2]["audio"]
                genders = "".join(sorted(speakers[name1]["gender"] + speakers[name2]["gender"]))

                room = room_names[base % len(room_names)]
                positions = [0, 1] if k % 2 == 0 else [1, 0]
                wet1 = reverberant(x1, starts[0], rooms[room][positions[0]])
                wet2 = reverberant(x2, starts[1], rooms[room][positions[1]])
                noise = noise_names[k % len(noise_names)]
                murmur = murmur_names[k % len(murmur_names)]
                noise_snr = SNR_LEVELS[(k + pair_index) % len(SNR_LEVELS)]
                murmur_snr = noise_snr

                dry1 = dry(x1, starts[0])
                dry2 = dry(x2, starts[1])
                clips = [
                    ("1_clean", make_clip(dry1, dry2, gap_db), "", "", ""),
                    ("2_room", make_clip(wet1, wet2, gap_db), room, "", ""),
                    ("3_noise", make_clip(dry1, dry2, gap_db, crop(rng, noises[noise]), noise_snr), "", noise, noise_snr),
                    ("4_murmur", make_clip(dry1, dry2, gap_db, crop(rng, murmurs[murmur]), murmur_snr), "", murmur, murmur_snr),
                ]
                for tier, (mix, s1, s2), clip_room, clip_noise, snr in clips:
                    clip_id = f"{tier}_{base:04d}"
                    write_clip(clip_id, mix, s1, s2)
                    rows.append([clip_id, tier, base, name1, name2, genders, gap_db, clip_room, clip_noise, snr,
                                 round(starts[0] / SR, 2), round(starts[1] / SR, 2)])
                base += 1

    with open(OUT / "speakers.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["speaker", "gender", "seconds", "usable_chunks"])
        writer.writerows(speaker_rows)
    with open(OUT / "metadata.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "tier", "base", "speaker1", "speaker2", "gender_pair", "gap_db", "room", "noise", "snr_db", "start1_s", "start2_s"])
        writer.writerows(rows)

    for tier in sorted(set(r[1] for r in rows)):
        print(f"{tier}: {sum(1 for r in rows if r[1] == tier)} mixtures")
    print(f"total: {len(rows)} mixtures from {base} speaker pairings, written to {OUT}")


if __name__ == "__main__":
    main()
