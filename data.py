import queue
import threading

import numpy as np
from scipy.signal import fftconvolve

SR = 8000
SEGMENT = 4 * SR


def rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-10)


class SpeechBank:
    def __init__(self, folder, split):
        self.audio = np.memmap(f"{folder}/{split}_audio.bin", dtype=np.int16, mode="r")
        self.starts = np.load(f"{folder}/{split}_starts.npy")
        self.lengths = np.load(f"{folder}/{split}_lengths.npy")
        speakers = np.load(f"{folder}/{split}_speakers.npy")
        self.speaker_ids = np.unique(speakers)
        self.utterances = {s: np.where(speakers == s)[0] for s in self.speaker_ids}

    def random_crop(self, rng, speaker, length):
        for _ in range(10):
            u = rng.choice(self.utterances[speaker])
            start = self.starts[u] + rng.integers(0, self.lengths[u] - length + 1)
            x = self.audio[start:start + length].astype(np.float32) / 32768
            if rms(x) > 0.005:
                break
        return x


def random_rir(rng, rt60):
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    tail = tail / np.sqrt(np.sum(tail ** 2))
    drr_db = rng.uniform(0, 10)
    rir = tail * 10 ** (-drr_db / 20)
    rir[0] = 1.0
    return rir


def add_reverb(x, rir):
    return fftconvolve(x, rir)[:len(x)]


def random_noise(rng, noise, length):
    env = rng.integers(0, noise.shape[0])
    start = rng.integers(0, noise.shape[1] - length)
    return noise[env, start:start + length]


def make_mixture(rng, bank, noise, length, reverb_prob, noise_prob):
    spk1, spk2 = rng.choice(bank.speaker_ids, 2, replace=False)
    s1 = bank.random_crop(rng, spk1, length)
    s2 = bank.random_crop(rng, spk2, length)

    if rng.random() < reverb_prob:
        rt60 = rng.uniform(0.2, 0.6)
        s1 = add_reverb(s1, random_rir(rng, rt60))
        s2 = add_reverb(s2, random_rir(rng, rt60))

    gap_db = rng.uniform(-5, 5)
    s2 = s2 * rms(s1) / rms(s2) * 10 ** (-gap_db / 20)
    mix = s1 + s2

    if rng.random() < noise_prob:
        snr_db = rng.uniform(5, 20)
        n = random_noise(rng, noise, length)
        mix = mix + n * rms(s1 + s2) / rms(n) * 10 ** (-snr_db / 20)

    level_db = rng.uniform(-35, -15)
    scale = 10 ** (level_db / 20) / rms(mix)
    peak = np.max(np.abs(mix)) * scale
    if peak > 0.99:
        scale = scale * 0.99 / peak

    mix = (mix * scale).astype(np.float32)
    ref = (np.stack([s1, s2]) * scale).astype(np.float32)
    return mix, ref


def make_batch(rng, bank, noise, batch_size, reverb_prob, noise_prob):
    mixes, refs = [], []
    for _ in range(batch_size):
        mix, ref = make_mixture(rng, bank, noise, SEGMENT, reverb_prob, noise_prob)
        mixes.append(mix)
        refs.append(ref)
    return np.stack(mixes), np.stack(refs)


class BatchLoader:
    def __init__(self, rng, bank, noise, batch_size, reverb_prob, noise_prob, prefetch=8):
        self.rng = rng
        self.bank = bank
        self.noise = noise
        self.batch_size = batch_size
        self.reverb_prob = reverb_prob
        self.noise_prob = noise_prob
        self.queue = queue.Queue(maxsize=prefetch)
        threading.Thread(target=self.fill, daemon=True).start()

    def fill(self):
        while True:
            batch = make_batch(self.rng, self.bank, self.noise, self.batch_size, self.reverb_prob, self.noise_prob)
            self.queue.put(batch)

    def next(self):
        return self.queue.get()
