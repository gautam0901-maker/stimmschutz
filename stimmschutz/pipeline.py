"""The Stimmschutz pipeline with an attacker-in-the-loop.

  original ─▶ content features ─▶ rhythm warp (random) ─▶ kNN match to a one-time voice
           ─▶ HiFi-GAN ─▶ loudness ─▶ voice attacker ─▶ (unsafe? new voice + stronger rhythm, retry)

The random generator is seeded from the operating system for every run and never saved,
so the transformation cannot be replayed or inverted from stored parameters.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import rhythm
from .attacks import Baseline, make_baseline, traffic_light, voice_risk
from .audio import SR, median_f0, normalize_loudness
from .voicepool import choose_voice


@dataclass
class Settings:
    voice_mode: str = "same"       # same | opposite | any
    n_speakers: int = 6
    topk_range: tuple = (4, 8)
    rhythm: bool = True
    rhythm_strength: float = 1.0
    max_attempts: int = 3
    target_risk: float = 0.25


@dataclass
class Attempt:
    number: int
    voice: list
    topk: int
    rhythm_strength: float
    risk: float
    similarity: float
    seconds: float


@dataclass
class Result:
    audio: np.ndarray
    risk: float
    light: str
    similarity: float
    baseline: Baseline
    timing_similarity: float
    attempts: list = field(default_factory=list)
    f0_original: float = float("nan")
    f0_anonymized: float = float("nan")
    rhythm_original: dict = field(default_factory=dict)
    rhythm_anonymized: dict = field(default_factory=dict)
    seconds_total: float = 0.0
    realtime_factor: float = 0.0


def anonymize(y: np.ndarray, engine, pool, verifier, settings: Settings, log=print) -> Result:
    t_start = time.perf_counter()
    rng = np.random.default_rng()           # fresh OS entropy, never stored
    y = normalize_loudness(y)
    f0 = median_f0(y)

    log("analysing speech (content features, syllables, pauses) ...")
    feats = engine.features(y)
    units = rhythm.segment(y)

    impostors = [s.clip for s in rng.permutation(np.array(pool, dtype=object))[:6]]
    base = make_baseline(verifier, y, impostors)

    best: tuple | None = None
    attempts = []
    for k in range(1, settings.max_attempts + 1):
        t0 = time.perf_counter()
        strength = settings.rhythm_strength * (1.0 + 0.35 * (k - 1))   # stronger on each retry
        voice_feats, voice_ids = choose_voice(pool, f0, rng, settings.n_speakers, settings.voice_mode)
        topk = int(rng.integers(settings.topk_range[0], settings.topk_range[1] + 1))

        q = feats
        if settings.rhythm and units:
            q = rhythm.apply_warp(feats, units, rhythm.make_factors(units, rng, strength))
        out = engine.vocode(engine.match(q, voice_feats, topk=topk))
        out = normalize_loudness(out)

        risk, sim = voice_risk(verifier, base, out)
        attempts.append(Attempt(k, voice_ids, topk, round(strength, 2), round(risk, 3), round(sim, 3),
                                round(time.perf_counter() - t0, 1)))
        log(f"attempt {k}: re-identification risk {risk:.2f} ({traffic_light(risk)})")
        if best is None or risk < best[0]:
            best = (risk, sim, out)
        if risk < settings.target_risk:
            break

    risk, sim, out = best
    total = time.perf_counter() - t_start
    return Result(
        audio=out, risk=risk, light=traffic_light(risk), similarity=sim, baseline=base,
        timing_similarity=rhythm.timing_similarity(y, out), attempts=attempts,
        f0_original=f0, f0_anonymized=median_f0(out),
        rhythm_original=rhythm.duration_stats(units), rhythm_anonymized=rhythm.duration_stats(rhythm.segment(out)),
        seconds_total=total, realtime_factor=total / max(len(y) / SR, 1e-6),
    )
