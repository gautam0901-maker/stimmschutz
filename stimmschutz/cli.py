"""Command-line interface.

  python run.py setup                  download models + build the voice pool (once)
  python run.py record                 speak into the microphone, hear the anonymized version
  python run.py anonymize -i in.wav    anonymize an existing file
  python run.py info                   show what is installed
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, ProgressColumn, SpinnerColumn, TextColumn, TimeRemainingColumn
from rich.text import Text
from rich.table import Table

from . import __version__
from .audio import SR, load_16k, play, record, trim_silence, write_wav

ROOT = Path(__file__).resolve().parent.parent
console = Console()
LIGHT = {"green": "[bold green]🟢 SAFE[/]", "yellow": "[bold yellow]🟡 UNSURE[/]", "red": "[bold red]🔴 NOT SAFE[/]"}


def banner() -> None:
    console.print(Panel.fit(
        f"[bold]Stimmschutz[/] {__version__}\n[dim]offline voice anonymization you can verify – nothing leaves this computer[/]",
        border_style="cyan"))


class AmountColumn(ProgressColumn):
    """Shows MB for downloads and plain counts for everything else."""

    def render(self, task):
        if task.total and task.total > 10_000:
            return Text(f"{task.completed / 1e6:.0f}/{task.total / 1e6:.0f} MB")
        return Text(f"{task.completed:.0f}/{task.total:.0f}" if task.total else "")


def progress() -> Progress:
    return Progress(SpinnerColumn(), TextColumn("{task.description}"), BarColumn(), AmountColumn(),
                    TimeRemainingColumn(), console=console, transient=False)


def load_engine(assets: Path, threads: int):
    from .engine import VoiceEngine
    with console.status("loading voice engine (WavLM-Large + HiFi-GAN) ..."):
        t = time.perf_counter()
        eng = VoiceEngine(assets, threads)
    console.print(f"[green]✓[/] engine loaded in {time.perf_counter() - t:.1f}s "
                  f"([dim]WavLM {eng.params['wavlm_million']}M, vocoder {eng.params['vocoder_million']}M params[/])")
    return eng


# ------------------------------------------------------------------------ commands

def cmd_setup(a) -> None:
    from .engine import ensure_assets
    from .voicepool import build_pool
    banner()
    with progress() as p:
        ensure_assets(a.assets, p)
    console.print("[green]✓[/] models ready")
    eng = load_engine(a.assets, a.threads)
    console.print(f"building voice pool from [bold]{a.pool}[/] (one-time; takes a few minutes on a CPU) ...")
    with progress() as p:
        cache = build_pool(a.pool, eng, a.assets, a.pool_speakers, a.pool_minutes, p, console)
    console.print(f"[green]✓[/] voice pool ready: {len(list(cache.glob('*.pt')))} speakers in {cache}")
    console.print("\nNext:  [bold]python run.py record[/]")


def run_pipeline(y: np.ndarray, a, source_label: str) -> None:
    from .attacks import load_verifier, word_check
    from .pipeline import Settings, anonymize
    from .voicepool import load_pool

    y = trim_silence(y)
    dur = len(y) / SR
    if dur < 3:
        console.print("[red]Recording too short – please speak for at least 3 seconds (10–30 s works best).[/]")
        sys.exit(1)

    eng = load_engine(a.assets, a.threads)
    pool = load_pool(a.assets)
    with console.status("loading speaker-recognition attacker ..."):
        ver = load_verifier(a.assets, eng, a.verifier)
    console.print(f"[green]✓[/] {len(pool)} pool voices, attacker: {ver.name}")

    settings = Settings(voice_mode=a.voice, n_speakers=a.speakers, rhythm=not a.no_rhythm,
                        rhythm_strength=a.rhythm_strength, max_attempts=a.attempts)
    res = anonymize(y, eng, pool, ver, settings, log=lambda m: console.print(f"  [dim]{m}[/]"))

    out_dir = a.out / datetime.now().strftime("%Y%m%d-%H%M%S")
    write_wav(out_dir / "original.wav", y)
    write_wav(out_dir / "anonymized.wav", res.audio)

    wc = None
    if a.word_check:
        with console.status("word check: transcribing original and result (Whisper) ..."):
            wc = word_check(y, res.audio, a.whisper_model, a.language)

    # ---------------- report
    t = Table(title="Stimmschutz report", show_header=True, header_style="bold cyan")
    t.add_column("check")
    t.add_column("result", justify="right")
    t.add_column("meaning", style="dim")
    t.add_row("Re-identification risk", f"{res.risk:.2f}  {LIGHT[res.light]}",
              "0 = like a stranger, 1 = clearly the same person")
    t.add_row("Speaker similarity (raw)", f"{res.similarity:.3f}",
              f"same person ≈ {res.baseline.genuine:.3f}, other people ≈ {res.baseline.impostor:.3f}")
    t.add_row("Timing pattern similarity", f"{res.timing_similarity:.2f}", "speaking-rate contour, 1 = identical timing")
    t.add_row("Median pitch", f"{res.f0_original:.0f} → {res.f0_anonymized:.0f} Hz", "personal pitch level replaced")
    t.add_row("Syllables / mean length",
              f"{res.rhythm_original.get('mean_syllable_s', 0):.3f} → {res.rhythm_anonymized.get('mean_syllable_s', 0):.3f} s",
              "syllable timing randomized" if not a.no_rhythm else "rhythm module off")
    t.add_row("Attempts", str(len(res.attempts)), "new one-time voice + stronger rhythm on each retry")
    t.add_row("Speed", f"{res.seconds_total:.1f}s for {dur:.1f}s audio", f"real-time factor {res.realtime_factor:.2f} on CPU")
    if wc is not None:
        if wc.available:
            t.add_row("Word check", f"{len(wc.differences)} differences", f"word error rate {wc.wer:.1%}")
        else:
            t.add_row("Word check", "skipped", wc.note)
    console.print(t)

    if wc is not None and wc.available and wc.differences:
        d = Table(title="Only these places need listening", header_style="bold yellow")
        d.add_column("…before")
        d.add_column("original")
        d.add_column("anonymized")
        for x in wc.differences[:20]:
            d.add_row(x["context"], x["original"] or "–", x["anonymized"] or "–")
        console.print(d)

    console.print(f"[dim]Attacker: {ver.name} ({ver.strength}). This is a prototype estimate, not a guarantee. "
                  "Words, names and speaking style can still identify a person.[/]")

    report = {
        "version": __version__, "source": source_label, "duration_s": round(dur, 2),
        "risk": round(res.risk, 3), "light": res.light, "similarity": round(res.similarity, 3),
        "baseline_genuine": round(res.baseline.genuine, 3), "baseline_impostor": round(res.baseline.impostor, 3),
        "timing_similarity": round(res.timing_similarity, 3),
        "f0_original_hz": round(res.f0_original, 1), "f0_anonymized_hz": round(res.f0_anonymized, 1),
        "rhythm_original": res.rhythm_original, "rhythm_anonymized": res.rhythm_anonymized,
        "attempts": [vars(x) for x in res.attempts], "verifier": ver.name,
        "seconds_total": round(res.seconds_total, 1), "realtime_factor": round(res.realtime_factor, 2),
        "word_check": None if wc is None else {k: v for k, v in vars(wc).items()},
        "note": "Voice IDs of the one-time voice are listed for research only; random seeds are not stored.",
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    console.print(f"\n[bold]Saved:[/] {out_dir}")

    if not a.no_play:
        console.print("▶ playing [bold]original[/] ...")
        play(y)
        console.print("▶ playing [bold]anonymized[/] ...")
        play(res.audio)


def cmd_record(a) -> None:
    banner()
    if a.seconds:
        console.print(f"🎙  Recording for {a.seconds:.0f} seconds – speak now ...")
    else:
        console.print("🎙  Recording – speak naturally for 10–30 seconds, then press [bold]Enter[/] to stop.")
    y = record(a.seconds)
    console.print(f"[green]✓[/] recorded {len(y) / SR:.1f}s")
    run_pipeline(y, a, "microphone")


def cmd_anonymize(a) -> None:
    banner()
    y = load_16k(a.input)
    console.print(f"[green]✓[/] loaded {a.input} ({len(y) / SR:.1f}s)")
    run_pipeline(y, a, str(a.input))


def cmd_info(a) -> None:
    banner()
    rows = []
    for mod in ["torch", "numpy", "scipy", "rich", "sounddevice", "soundfile", "speechbrain", "resemblyzer", "whisper"]:
        try:
            m = __import__(mod)
            rows.append((mod, getattr(m, "__version__", "installed"), "✓"))
        except Exception as e:
            rows.append((mod, type(e).__name__, "–"))
    t = Table(title="Environment")
    for c in ("package", "version", ""):
        t.add_column(c)
    for r in rows:
        t.add_row(*r)
    console.print(t)
    console.print(f"assets folder: {a.assets}  (models: {'✓' if (a.assets / 'models' / 'WavLM-Large.pt').exists() else '–'}, "
                  f"pool: {'✓' if (a.assets / 'pool' / 'ACTIVE').exists() else '–'})")


# ---------------------------------------------------------------------------- main

def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="stimmschutz", description="Offline voice anonymization you can verify (prototype).")
    p.add_argument("--assets", type=Path, default=ROOT / "assets", help="where models and the voice pool are stored")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = automatic)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("setup", help="download models and build the voice pool (once)")
    s.add_argument("--pool", default="librispeech", help="librispeech | arctic | dir:<folder>")
    s.add_argument("--pool-speakers", type=int, default=30)
    s.add_argument("--pool-minutes", type=float, default=2.5, help="minutes of speech per pool speaker")
    s.set_defaults(fn=cmd_setup)

    def common(sp):
        sp.add_argument("--out", type=Path, default=ROOT / "outputs")
        sp.add_argument("--voice", choices=["same", "opposite", "any"], default="same",
                        help="pitch range of the new voice (same = most natural)")
        sp.add_argument("--speakers", type=int, default=6, help="pool speakers mixed into the one-time voice")
        sp.add_argument("--attempts", type=int, default=3, help="max retries if the attacker still recognizes you")
        sp.add_argument("--rhythm-strength", type=float, default=1.0)
        sp.add_argument("--no-rhythm", action="store_true", help="disable the rhythm module (for comparison)")
        sp.add_argument("--verifier", choices=["auto", "ecapa", "ge2e", "builtin"], default="auto")
        sp.add_argument("--word-check", action="store_true", help="compare transcripts with Whisper (optional)")
        sp.add_argument("--whisper-model", default="base")
        sp.add_argument("--language", default=None, help="e.g. en or de (default: auto-detect)")
        sp.add_argument("--no-play", action="store_true")

    r = sub.add_parser("record", help="record your voice and anonymize it")
    r.add_argument("--seconds", type=float, default=None, help="fixed length (default: stop with Enter)")
    common(r)
    r.set_defaults(fn=cmd_record)

    an = sub.add_parser("anonymize", help="anonymize an audio file")
    an.add_argument("-i", "--input", type=Path, required=True)
    common(an)
    an.set_defaults(fn=cmd_anonymize)

    i = sub.add_parser("info", help="show installed packages and assets")
    i.set_defaults(fn=cmd_info)

    a = p.parse_args(argv)
    try:
        a.fn(a)
    except KeyboardInterrupt:
        console.print("\n[dim]stopped[/]")
    except RuntimeError as e:
        console.print(f"[red]Error:[/] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
