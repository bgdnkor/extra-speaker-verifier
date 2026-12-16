#!/usr/bin/env python3
"""Stress-test the verifier on synthetic degradations of the bundled samples.

Variants (applied to the 9 clean test clips, 3 per enrolled character):
  * clean              - baseline
  * short_1.5s         - first 1.5 seconds only (under 2 s)
  * noise_15db         - additive white noise at 15 dB SNR
  * noise_10db         - additive white noise at 10 dB SNR
  * reverb_mild        - synthetic room impulse response, RT60 ~0.35 s, 30% wet
  * music_bed          - low-level C-major chord loop (~ -18 dB relative)
  * pitch_up_2st       - +2 semitone pitch/tempo shift (simulated excited delivery)
  * pitch_down_2st     - -2 semitone pitch/tempo shift (simulated subdued delivery)

Run from the project root:

    python scripts/robustness_eval.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from speakerverifier.audio import load_wav  # noqa: E402
from speakerverifier.model import decide, enroll, score_clip  # noqa: E402

SAMPLES = ROOT / "samples"
SR = 16000


def write_wav(path: Path, samples: np.ndarray) -> None:
    peak = float(np.max(np.abs(samples))) or 1.0
    data = samples / peak * 0.7
    pcm = np.clip(data * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def add_noise(x: np.ndarray, snr_db: float, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(x**2)) or 1e-6
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    return x + rng.normal(0.0, np.sqrt(noise_power), size=len(x)).astype(np.float32)


def add_reverb(x: np.ndarray, rt60: float = 0.35, wet: float = 0.3, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_ir = int(rt60 * SR)
    t = np.arange(n_ir) / SR
    ir = rng.normal(0.0, 1.0, size=n_ir) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0
    ir = ir / np.sqrt(np.sum(ir**2))
    wet_sig = np.convolve(x, ir, mode="full")[: len(x)]
    return (1.0 - wet) * x + wet * wet_sig.astype(np.float32)


def add_music(x: np.ndarray, level_db: float = -18.0) -> np.ndarray:
    t = np.arange(len(x)) / SR
    # Simple C-major triad with a slow tremolo, looped over the clip.
    chord = (
        np.sin(2 * np.pi * 261.63 * t)
        + 0.8 * np.sin(2 * np.pi * 329.63 * t)
        + 0.7 * np.sin(2 * np.pi * 392.00 * t)
    ) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * t))
    sig_power = float(np.mean(x**2)) or 1e-6
    music_power = sig_power / (10.0 ** (level_db / 10.0))
    chord = chord / (float(np.mean(chord**2)) or 1.0) * np.sqrt(music_power)
    return (x + chord).astype(np.float32)


def pitch_shift(x: np.ndarray, semitones: float) -> np.ndarray:
    """Resample-based shift: changes pitch and tempo together (simple simulation)."""
    factor = 2.0 ** (semitones / 12.0)
    # Resampling by 1/factor speeds up (higher pitch) or slows down.
    up = int(round(1000 * factor))
    down = 1000
    g = int(np.gcd(up, down))
    return resample_poly(x, up // g, down // g).astype(np.float32)


def main() -> int:
    model = enroll(SAMPLES / "refs")
    clips = []
    for char in ("Mira", "Taro", "Nova"):
        for i in (1, 2, 3):
            clips.append((char, SAMPLES / "tests" / f"{char}_test{i}.wav"))

    variants = {
        "clean": lambda x: x,
        "short_1.5s": lambda x: x[: int(1.5 * SR)],
        "noise_15db": lambda x: add_noise(x, 15.0),
        "noise_10db": lambda x: add_noise(x, 10.0),
        "reverb_mild": lambda x: add_reverb(x),
        "music_bed": lambda x: add_music(x),
        "pitch_up_2st": lambda x: pitch_shift(x, 2.0),
        "pitch_down_2st": lambda x: pitch_shift(x, -2.0),
    }

    results = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, fn in variants.items():
            passed = 0
            correct_id = 0
            reasons: dict[str, int] = {}
            confs = []
            for idx, (char, path) in enumerate(clips):
                clip = load_wav(path)
                out = tmp / f"{name}_{idx}.wav"
                write_wav(out, fn(clip.samples))
                scored = score_clip(model, out)
                verdict, reason = decide(scored, char, model.threshold, model.unknown_threshold, model.margin_threshold)
                passed += verdict == "pass"
                correct_id += scored["best_character"] == char
                reasons[reason] = reasons.get(reason, 0) + 1
                confs.append(scored["confidence"])
            results.append(
                {
                    "variant": name,
                    "pass": passed,
                    "total": len(clips),
                    "correct_identity": correct_id,
                    "reasons": reasons,
                    "mean_confidence": round(float(np.mean(confs)), 3),
                    "min_confidence": round(float(np.min(confs)), 3),
                }
            )
    out = SAMPLES / "robustness.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("| Variant | Pass | Correct identity | Reasons | Mean conf | Min conf |")
    print("|---|---|---|---|---|---|")
    for r in results:
        reasons = ", ".join(f"{k}:{v}" for k, v in sorted(r["reasons"].items()))
        print(
            f"| {r['variant']} | {r['pass']}/{r['total']} | {r['correct_identity']}/{r['total']} | "
            f"{reasons} | {r['mean_confidence']} | {r['min_confidence']} |"
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
