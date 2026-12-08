"""Audio input/output, recording, playback and signal helpers.

Designed to work with as few compiled dependencies as possible:
- WAV files are read/written with the Python standard library (`wave`).
- `soundfile` is used for other formats (FLAC, OGG, MP3...) if it is installed.
- `sounddevice` is only needed for microphone recording and playback.
Written files contain audio only: no metadata (device, location, date) is copied.
"""

from __future__ import annotations

import threading
import wave
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SR = 16000          # sample rate used by the models
HOP = 320           # one WavLM frame = 20 ms
WIN = 400           # WavLM receptive window (25 ms)


# --------------------------------------------------------------------------- I/O

def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Read an audio file as mono float32 in [-1, 1]."""
    path = Path(path)
    try:
        import soundfile as sf
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return y.mean(axis=1), sr
    except ImportError:
        if path.suffix.lower() != ".wav":
            raise RuntimeError(
                f"Cannot read {path.suffix} without the 'soundfile' package. "
                "Install it (pip install soundfile) or convert the file to WAV."
            )
    with wave.open(str(path), "rb") as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        y = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        y = v.astype(np.float32) / float(1 << 23)
    elif width == 1:
        y = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise RuntimeError(f"Unsupported WAV sample width: {width} bytes")
    if ch > 1:
        y = y.reshape(-1, ch).mean(axis=1)
    return y, sr


def write_wav(path: str | Path, y: np.ndarray, sr: int = SR) -> None:
    """Write mono 16-bit PCM WAV without any metadata."""
    y = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
    pcm = (y * 32767.0).astype("<i2")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def resample(y: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    if sr_in == sr_out:
        return y.astype(np.float32)
    g = gcd(sr_in, sr_out)
    return resample_poly(y, sr_out // g, sr_in // g).astype(np.float32)


def load_16k(path: str | Path) -> np.ndarray:
    y, sr = read_audio(path)
    return resample(y, sr, SR)


# --------------------------------------------------------------- microphone / speaker

def record(seconds: float | None = None, sr: int = SR, device=None) -> np.ndarray:
    """Record from the microphone. With seconds=None, recording stops when Enter is pressed."""
    try:
        import sounddevice as sd
    except Exception as e:  # ImportError or PortAudio missing
        raise RuntimeError(
            "Microphone recording needs the 'sounddevice' package (pip install sounddevice). "
            "Alternative: record a WAV with any recorder app and use:  python run.py anonymize --input file.wav"
        ) from e

    if seconds:
        y = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32", device=device)
        sd.wait()
        return y[:, 0]

    chunks: list[np.ndarray] = []
    stop = threading.Event()

    def callback(indata, frames, time_info, status):  # noqa: ARG001
        chunks.append(indata[:, 0].copy())

    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", callback=callback, device=device):
        threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
        stop.wait()
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def play(y: np.ndarray, sr: int = SR) -> None:
    try:
        import sounddevice as sd
    except Exception:
        return
    sd.play(np.asarray(y, dtype=np.float32), sr)
    sd.wait()


# ------------------------------------------------------------------- signal helpers

def n_frames(n_samples: int) -> int:
    """Number of WavLM frames for a signal of n_samples (same formula as its CNN encoder)."""
    return max(0, (n_samples - WIN) // HOP + 1)


def frame_energy_db(y: np.ndarray) -> np.ndarray:
    """Per-frame RMS energy in dB, aligned 1:1 with WavLM frames."""
    t = n_frames(len(y))
    if t == 0:
        return np.zeros(0, dtype=np.float32)
    idx = np.arange(WIN)[None, :] + HOP * np.arange(t)[:, None]
    frames = y[idx]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    return (20 * np.log10(rms)).astype(np.float32)


def normalize_loudness(y: np.ndarray, target_dbfs: float = -20.0, peak: float = 0.95) -> np.ndarray:
    """Simple RMS loudness normalization with a peak limit (prevents clipping)."""
    y = np.asarray(y, dtype=np.float32)
    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    y = y * (10 ** (target_dbfs / 20) / rms)
    m = float(np.max(np.abs(y))) if len(y) else 0.0
    return y * (peak / m) if m > peak else y


def trim_silence(y: np.ndarray, threshold_db: float = 40.0) -> np.ndarray:
    """Remove leading/trailing silence (relative to the loudest frame)."""
    e = frame_energy_db(y)
    if len(e) == 0:
        return y
    voiced = np.where(e > e.max() - threshold_db)[0]
    if len(voiced) == 0:
        return y
    a = max(0, voiced[0] * HOP - HOP)
    b = min(len(y), voiced[-1] * HOP + WIN + HOP)
    return y[a:b]


def median_f0(y: np.ndarray, sr: int = SR, fmin: float = 60.0, fmax: float = 400.0) -> float:
    """Median fundamental frequency (Hz) of voiced frames, via normalized autocorrelation."""
    frame, hop = 1024, 256
    if len(y) < frame:
        return float("nan")
    lag_min, lag_max = int(sr / fmax), int(sr / fmin)
    n = (len(y) - frame) // hop + 1
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    fr = y[idx] * np.hanning(frame)[None, :]
    fr = fr - fr.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(fr, n=2 * frame, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :frame]
    ac0 = ac[:, :1] + 1e-12
    acn = ac / ac0
    seg = acn[:, lag_min:lag_max]
    best = seg.argmax(axis=1)
    strength = seg[np.arange(n), best]
    energy = 10 * np.log10(ac0[:, 0] / frame + 1e-12)
    voiced = (strength > 0.45) & (energy > energy.max() - 35)
    if voiced.sum() < 3:
        return float("nan")
    f0 = sr / (best[voiced] + lag_min)
    return float(np.median(f0))
