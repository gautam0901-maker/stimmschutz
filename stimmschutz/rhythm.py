"""Rhythm anonymization: randomly slow down / speed up syllables and stretch or shorten pauses.

Why: research (Tomashenko et al., Interspeech 2025) showed that sound durations can re-identify
speakers even after their voice was changed. Stimmschutz therefore changes the timing pattern too.

How (no speech recognition, works in any language):
1. Split the speech into syllable-like units using the loudness envelope (each syllable has a
   loudness peak; boundaries are the dips between peaks) and detect pauses.
2. Give every syllable a random duration factor (0.75–1.33x) that changes smoothly from syllable
   to syllable (AR(1) process), plus occasional emphasis (a clearly slower syllable).
3. Give every pause a random factor (0.5–1.5x).
4. Rescale so the total length stays within about ±6 % of the original.
5. Apply the warp to the content features BEFORE the vocoder, so the new audio is generated at the
   new tempo naturally (no time-stretch artefacts).
The random values come from a fresh random generator and are never stored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import find_peaks

from .audio import frame_energy_db


@dataclass
class Unit:
    start: int      # first frame
    end: int        # one past last frame
    kind: str       # "syl" or "pause"

    @property
    def length(self) -> int:
        return self.end - self.start


def _smooth(x: np.ndarray, n: int = 3) -> np.ndarray:
    if len(x) < n:
        return x
    k = np.ones(n) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def segment(y: np.ndarray, min_pause: int = 5, min_syl: int = 4, max_syl: int = 25,
            silence_below_db: float = 32.0) -> list[Unit]:
    """Syllable-like units and pauses on the 20 ms frame grid."""
    e = _smooth(frame_energy_db(y), 3)
    if len(e) == 0:
        return []
    thr = np.percentile(e, 95) - silence_below_db
    silent = e < thr

    # runs of speech / silence; short silences count as speech
    units: list[Unit] = []
    i, t = 0, len(e)
    while i < t:
        j = i
        while j < t and silent[j] == silent[i]:
            j += 1
        kind = "pause" if silent[i] and (j - i) >= min_pause else "speech"
        if units and units[-1].kind == kind == "speech":
            units[-1].end = j
        else:
            units.append(Unit(i, j, kind))
        i = j

    # split speech runs at energy dips -> syllables
    out: list[Unit] = []
    for u in units:
        if u.kind == "pause":
            out.append(u)
            continue
        seg = e[u.start:u.end]
        dips, _ = find_peaks(-seg, prominence=2.0, distance=min_syl)
        cuts = [0] + [int(d) for d in dips if min_syl <= d <= len(seg) - min_syl] + [len(seg)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            n = int(np.ceil((b - a) / max_syl))           # split overly long units evenly
            edges = np.linspace(a, b, n + 1).round().astype(int)
            for c, d in zip(edges[:-1], edges[1:]):
                if d > c:
                    out.append(Unit(u.start + c, u.start + d, "syl"))
    return out


def make_factors(units: list[Unit], rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Random duration factor for each unit (>1 = slower)."""
    f = np.ones(len(units))
    z = 0.0
    rho, sigma = 0.6, 0.13 * strength
    for i, u in enumerate(units):
        if u.kind == "syl":
            z = rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal()
            v = float(np.exp(sigma * z))
            if rng.random() < 0.07 * strength:          # occasional emphasis
                v *= 1.0 + 0.25 * strength
            f[i] = np.clip(v, 0.75, 1.45)
        else:
            f[i] = np.clip(np.exp(rng.uniform(-0.55, 0.35) * strength), 0.5, 1.5)

    # keep the total duration close to the original
    lengths = np.array([u.length for u in units], dtype=float)
    if lengths.sum() > 0:
        target = rng.uniform(0.94, 1.06) * lengths.sum()
        f *= target / max((lengths * f).sum(), 1e-9)
    return f


def apply_warp(feats: torch.Tensor, units: list[Unit], factors: np.ndarray) -> torch.Tensor:
    """Resample each unit of the feature sequence to its new length (linear interpolation)."""
    if not units:
        return feats
    t = feats.shape[0]
    parts = []
    covered = 0
    for u, fac in zip(units, factors):
        s, e = min(u.start, t), min(u.end, t)
        if e <= s:
            continue
        n_new = max(1, int(round((e - s) * fac)))
        pos = s + (np.arange(n_new) + 0.5) * (e - s) / n_new - 0.5
        pos = np.clip(pos, s, e - 1)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, e - 1)
        w = torch.from_numpy((pos - lo).astype(np.float32))[:, None]
        parts.append(feats[lo] * (1 - w) + feats[hi] * w)
        covered = e
    if covered < t:
        parts.append(feats[covered:])
    return torch.cat(parts)


# ------------------------------------------------------------- rhythm "attacker"

def rate_contour(y: np.ndarray, points: int = 200, window_frames: int = 100) -> np.ndarray:
    """Syllable-rate contour over time (syllables per 2 s window), resampled to fixed length."""
    units = segment(y)
    t = max((u.end for u in units), default=0)
    if t < 10:
        return np.zeros(points)
    onsets = np.zeros(t)
    for u in units:
        if u.kind == "syl":
            onsets[u.start] = 1
    rate = np.convolve(onsets, np.ones(window_frames), mode="same")
    return np.interp(np.linspace(0, t - 1, points), np.arange(t), rate)


def timing_similarity(original: np.ndarray, anonymized: np.ndarray) -> float:
    """Pearson correlation of speaking-rate contours (1 = same timing pattern, 0 = unrelated)."""
    a, b = rate_contour(original), rate_contour(anonymized)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def duration_stats(units: list[Unit]) -> dict:
    syl = np.array([u.length for u in units if u.kind == "syl"]) * 0.02
    pau = np.array([u.length for u in units if u.kind == "pause"]) * 0.02
    return {
        "syllables": int(len(syl)),
        "mean_syllable_s": round(float(syl.mean()), 3) if len(syl) else 0.0,
        "pauses": int(len(pau)),
        "mean_pause_s": round(float(pau.mean()), 3) if len(pau) else 0.0,
    }
