"""Voice pool and one-time voices.

The new voice is built from many other speakers' speech features. For every recording a fresh,
random mix of pool speakers is chosen (a "one-time voice"), so:
- the output never copies one real person, and
- two recordings of the same source get different voices (harder to link them).

Pool sources:
  librispeech  – LibriSpeech dev-clean (40 speakers, CC BY 4.0, ~340 MB download, needs 'soundfile')
  arctic       – CMU ARCTIC (up to 18 speakers, WAV files, permissive licence)
  dir:<path>   – your own folder: one sub-folder per speaker, or one audio file per speaker
"""

from __future__ import annotations

import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .audio import SR, load_16k, median_f0, trim_silence

LIBRISPEECH_URLS = [
    "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "https://us.openslr.org/resources/12/dev-clean.tar.gz",
    "https://openslr.elda.org/resources/12/dev-clean.tar.gz",
]
ARCTIC_SPEAKERS = ["bdl", "slt", "clb", "rms", "jmk", "awb", "ksp", "aew", "ahw",
                   "aup", "axb", "eey", "fem", "gka", "ljm", "lnh", "rxr", "slp"]
ARCTIC_URL = "http://festvox.org/cmu_arctic/packed/cmu_us_{}_arctic.tar.bz2"
AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


@dataclass
class PoolSpeaker:
    sid: str
    f0: float
    feats: torch.Tensor      # (N, 1024) float16
    clip: np.ndarray         # ~10 s of raw audio (float32) for attacker baselines


# ------------------------------------------------------------------ collecting audio

def _collect_dir(path: Path) -> dict[str, list[Path]]:
    path = Path(path)
    subdirs = [d for d in sorted(path.iterdir()) if d.is_dir()]
    if subdirs:
        return {d.name: sorted(p for p in d.rglob("*") if p.suffix.lower() in AUDIO_EXT) for d in subdirs}
    return {p.stem.split(".")[0]: [p] for p in sorted(path.iterdir()) if p.suffix.lower() in AUDIO_EXT}


def _collect_librispeech(data: Path, progress) -> dict[str, list[Path]]:
    from .engine import download
    root = data / "LibriSpeech" / "dev-clean"
    if not root.exists():
        tgz = data / "dev-clean.tar.gz"
        if not tgz.exists():
            last = None
            for url in LIBRISPEECH_URLS:
                try:
                    download(url, tgz, progress, "LibriSpeech dev-clean")
                    break
                except OSError as e:
                    last = e
            else:
                raise RuntimeError(f"Could not download LibriSpeech ({last}). Try:  --pool arctic")
        with tarfile.open(tgz) as tf:
            tf.extractall(data, filter="data") if hasattr(tarfile, "data_filter") else tf.extractall(data)
    return {d.name: sorted(d.rglob("*.flac")) for d in sorted(root.iterdir()) if d.is_dir()}


def _collect_arctic(data: Path, progress, max_speakers: int) -> dict[str, list[Path]]:
    from .engine import download
    out = {}
    for spk in ARCTIC_SPEAKERS[:max_speakers]:
        folder = data / f"cmu_us_{spk}_arctic"
        if not folder.exists():
            tbz = data / f"cmu_us_{spk}_arctic.tar.bz2"
            try:
                if not tbz.exists():
                    download(ARCTIC_URL.format(spk), tbz, progress, f"ARCTIC {spk}")
                with tarfile.open(tbz) as tf:
                    tf.extractall(data, filter="data") if hasattr(tarfile, "data_filter") else tf.extractall(data)
            except Exception:
                continue  # skip speakers that are not available
        wavs = sorted((folder / "wav").glob("*.wav"))
        if wavs:
            out[spk] = wavs
    return out


# ---------------------------------------------------------------------- building

def build_pool(source: str, engine, assets: Path, max_speakers: int = 30, minutes: float = 2.5,
               progress=None, console=None) -> Path:
    """Compute and cache WavLM features for each pool speaker (one-time, a few minutes on CPU)."""
    data = assets / "data"
    data.mkdir(parents=True, exist_ok=True)
    if source == "librispeech":
        files = _collect_librispeech(data, progress)
        name = "librispeech"
    elif source == "arctic":
        files = _collect_arctic(data, progress, max_speakers)
        name = "arctic"
    elif source.startswith("dir:"):
        files = _collect_dir(Path(source[4:]))
        name = "dir_" + Path(source[4:]).name
    else:
        raise ValueError(f"Unknown pool source: {source}")

    files = dict(list(files.items())[:max_speakers])
    if len(files) < 2:
        raise RuntimeError("The voice pool needs at least 2 speakers.")
    cache = assets / "pool" / name
    cache.mkdir(parents=True, exist_ok=True)

    task = progress.add_task(f"voice pool ({len(files)} speakers)", total=len(files)) if progress else None
    for sid, paths in files.items():
        out = cache / f"{sid}.pt"
        if out.exists():
            if progress:
                progress.advance(task)
            continue
        audio, total = [], 0.0
        for p in paths:
            y = trim_silence(load_16k(p))
            audio.append(y)
            total += len(y) / SR
            if total >= minutes * 60:
                break
        y = np.concatenate(audio)[: int(minutes * 60 * SR)]
        feats = engine.features(y).half()
        torch.save({"sid": sid, "f0": median_f0(y), "feats": feats,
                    "clip": y[: 10 * SR].astype(np.float32)}, out)
        if progress:
            progress.advance(task)
    (assets / "pool" / "ACTIVE").write_text(name)
    return cache


def load_pool(assets: Path) -> list[PoolSpeaker]:
    active = assets / "pool" / "ACTIVE"
    if not active.exists():
        raise RuntimeError("No voice pool yet. Run:  python run.py setup")
    cache = assets / "pool" / active.read_text().strip()
    pool = []
    for p in sorted(cache.glob("*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        pool.append(PoolSpeaker(d["sid"], float(d["f0"]), d["feats"], d["clip"]))
    return pool


# ------------------------------------------------------------------ one-time voice

def choose_voice(pool: list[PoolSpeaker], user_f0: float, rng: np.random.Generator,
                 n_speakers: int = 6, mode: str = "same") -> tuple[torch.Tensor, list[str]]:
    """Pick a random mix of pool speakers as this recording's one-time voice.

    mode='same'     – speakers in a similar pitch range (most natural result)
    mode='opposite' – speakers in a different pitch range
    mode='any'      – any speakers
    """
    cands = list(pool)
    if mode != "any" and not np.isnan(user_f0):
        low = user_f0 < 165.0
        same = [s for s in pool if not np.isnan(s.f0) and (s.f0 < 165.0) == low]
        other = [s for s in pool if not np.isnan(s.f0) and (s.f0 < 165.0) != low]
        pick = same if mode == "same" else other
        if len(pick) >= 2:
            cands = pick
    n = min(n_speakers, len(cands))
    chosen = [cands[i] for i in rng.choice(len(cands), size=n, replace=False)]
    feats = torch.cat([s.feats for s in chosen]).float()
    return feats, [s.sid for s in chosen]
