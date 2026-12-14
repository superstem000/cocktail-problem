import re
import subprocess
import sys
import urllib.request
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import imageio_ffmpeg

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "test_sources_raw"
OUT = ROOT / "data" / "test_sources"
SR = 8000
HEADERS = {"User-Agent": "Mozilla/5.0"}
READABLE = {".wav", ".flac", ".mp3", ".ogg"}

SOURCES = [
    ("speech", "F_michelle_obama", "https://obamawhitehouse.archives.gov/WeeklyAddress/2014/051014-LWRFRC/051014_WeeklyAddress.mp3", 1, None),
    ("speech", "F_jill_biden", "https://www.pbs.org/video/jill-bidens-full-speech-2020-dnc-night-2-mlxikh", 0, None),
    ("speech", "F_melania_trump", "https://www.youtube.com/watch?v=oyNxhDTe2tk", 0, None),
    ("speech", "F_nikki_haley", "https://www.pbs.org/video/nikki-haleys-full-speech-2020-rnc-night-1-jgo77z/", 0, None),
    ("speech", "M_barack_obama", "https://obamawhitehouse.archives.gov/videos/2009/January/20090124_WeeklyAddress.mp3", 1, None),
    ("speech", "M_joe_biden", "https://obamawhitehouse.archives.gov/videos/2016/October/20161029_VPOTUS_Weekly_Address.mp3", 1, None),
    ("speech", "M_donald_trump", "https://www.youtube.com/watch?v=6h5_d3DUdR4", 0, None),
    ("speech", "M_tim_scott", "https://www.pbs.org/video/sen-tim-scotts-full-speech-2020-rnc-night-1-altqav/", 0, None),
    ("rir", "auditorium_pos1", "https://webfiles.york.ac.uk/OPENAIR/IRs/arthur-sykes-rymer-auditorium-university-york/b-format/s1r4.wav", 0, None),
    ("rir", "auditorium_pos2", "https://webfiles.york.ac.uk/OPENAIR/IRs/arthur-sykes-rymer-auditorium-university-york/b-format/s2r4.wav", 0, None),
    ("rir", "chamber_pos1", "https://webfiles.york.ac.uk/OPENAIR/IRs/york-guildhall-council-chamber/b-format/councilchamber_s2_r1_ir_1_96000.wav", 0, None),
    ("rir", "chamber_pos2", "https://webfiles.york.ac.uk/OPENAIR/IRs/york-guildhall-council-chamber/b-format/councilchamber_s3_r1_ir_1_96000.wav", 0, None),
    ("rir", "church_pos1", "https://webfiles.york.ac.uk/OPENAIR/IRs/st-matthews-church-walsall/mono/ir_-_location_1_s1_-_r1.wav", 0, None),
    ("rir", "church_pos2", "https://webfiles.york.ac.uk/OPENAIR/IRs/st-matthews-church-walsall/mono/ir_-_location_5_s2_-_r1.wav", 0, None),
    ("noise", "rain", "https://freesound.org/s/430824", 0, None),
    ("noise", "fan", "https://freesound.org/s/260681", 0, None),
    ("noise", "vacuum", "https://freesound.org/s/325177", 0, None),
    ("noise", "aircon", "https://freesound.org/s/240287/", 10, 125),
    ("murmur", "conference", "https://freesound.org/s/136977", 0, None),
    ("murmur", "hall_event", "https://freesound.org/s/32378", 0, None),
    ("murmur", "wedding", "https://freesound.org/people/toonothing/sounds/180929/", 0, None),
    ("murmur", "pub", "https://freesound.org/s/250192", 0, None),
]


def get(url):
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def raw_file(category, name):
    found = sorted(f for f in (RAW / category).glob(name + ".*") if f.suffix not in {".part", ".ytdl"})
    return found[0] if found else None


def download(category, name, url):
    folder = RAW / category
    folder.mkdir(parents=True, exist_ok=True)
    if "youtube.com" in url or "pbs.org" in url:
        command = [sys.executable, "-m", "yt_dlp", "-f", "bestaudio/best", "-o", str(folder / (name + ".%(ext)s")), url]
        subprocess.run(command, check=True)
        return
    if "freesound.org" in url:
        page = get(url).decode("utf-8", errors="ignore")
        match = re.search(r"https://cdn\.freesound\.org/previews/[^\"']+-hq\.mp3", page)
        if match is None:
            print(f"  no preview link found, download {url} by hand and save it as {folder / (name + '.mp3')}")
            return
        url = match.group(0)
    extension = Path(url.split("?")[0]).suffix
    (folder / (name + extension)).write_bytes(get(url))


def to_wav(path):
    wav = path.with_suffix(".wav")
    if not wav.exists():
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", str(wav)], check=True)
    return wav


def convert(category, name, path, start, end):
    if path.suffix.lower() not in READABLE:
        path = to_wav(path)
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if category == "rir":
        x = x[:, 0]
    else:
        x = x.mean(axis=1)
    first = int(start * sr)
    last = len(x) if end is None else int(end * sr)
    x = x[first:last]
    g = gcd(sr, SR)
    x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    out = OUT / category / (name + ".wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, x, SR, subtype="FLOAT")
    return len(x) / SR


def main():
    failed = []
    for category, name, url, start, end in SOURCES:
        print(f"{category}/{name}")
        try:
            if raw_file(category, name) is None:
                download(category, name, url)
            path = raw_file(category, name)
            if path is None:
                failed.append(f"{category}/{name}")
                continue
            seconds = convert(category, name, path, start, end)
            print(f"  {path.name} -> {seconds:.0f} s")
        except Exception as error:
            print(f"  FAILED: {error}")
            failed.append(f"{category}/{name}")
    print()
    print("missing:" if failed else "all sources ready", ", ".join(failed))


if __name__ == "__main__":
    main()
