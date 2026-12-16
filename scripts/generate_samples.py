#!/usr/bin/env python3
"""Regenerate the bundled synthetic sample clips with Piper TTS (MIT voices).

The generated WAV files are committed to ``samples/`` so tests run fully
offline without Piper or any model weights.  To regenerate:

    pip install piper-tts
    python scripts/generate_samples.py --voices-dir /path/to/piper/voices

Voices used (all from https://huggingface.co/rhasspy/piper-voices, MIT):
  * Mira  -> en_US-amy-medium
  * Taro  -> en_US-ryan-medium
  * Nova  -> en_US-lessac-medium
  * Kai   -> en_US-joe-medium (unknown male speaker, not enrolled)
  * Zoe   -> en_US-kristin-medium (unknown female speaker, not enrolled)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"

VOICES = {
    "Mira": "en_US-amy-medium",
    "Taro": "en_US-ryan-medium",
    "Nova": "en_US-lessac-medium",
    "Kai": "en_US-joe-medium",
    "Zoe": "en_US-kristin-medium",
}

REFS = {
    "Mira": [
        "Welcome back to the studio, today we are painting the morning sky.",
        "Please remember to water the plants before the evening meeting starts.",
        "The little lantern flickered as the wind crossed the quiet harbor.",
        "The bakery on the corner sells the best cinnamon rolls in town.",
        "Could you pass me the blue notebook and a fresh pencil please.",
    ],
    "Taro": [
        "Hold the wrench steady while I tighten the bolt on the left wheel.",
        "The delivery van should arrive before noon with the new shelves.",
        "We measured the bridge twice and the numbers matched perfectly.",
        "Please check the tire pressure before we drive up the mountain road.",
        "The workshop lights flickered when the generator kicked in.",
    ],
    "Nova": [
        "Good evening everyone, here is the weather report for the coast.",
        "A gentle breeze will roll in from the west after sunset tonight.",
        "Tomorrow morning brings clear skies and a slightly cooler afternoon.",
        "A small fishing boat returned to the harbor before the storm arrived.",
        "Residents are advised to carry an umbrella through Thursday morning.",
    ],
}

TESTS = {
    "Mira": [
        "Our next lesson covers how to fold paper cranes in three easy steps.",
        "She packed a warm scarf and a notebook for the long train ride.",
        "The museum opens at nine and closes promptly at six on weekdays.",
    ],
    "Taro": [
        "Turn left at the bakery and keep walking until you see the red gate.",
        "The engine sounds much smoother after we replaced the old filter.",
        "We stacked the wooden crates neatly beside the garage door.",
    ],
    "Nova": [
        "Expect light rain near the hills and calm waters along the bay.",
        "Temperatures will rise slowly through the weekend across the valley.",
        "Strong winds are expected along the northern cliffs overnight.",
    ],
    "Kai": [
        "This is a brand new voice that was never used during enrollment.",
    ],
    "Zoe": [
        "Nobody enrolled this voice, so the verifier should treat it as unknown.",
    ],
}

SHORT_TEXT = "Hello there, welcome aboard the evening train."
NOISY_SOURCE = ("Mira", 0)  # Mira test clip 0 with added white noise


def synth(piper_bin: str, model: Path, text: str, out_wav: Path) -> None:
    proc = subprocess.run(
        [piper_bin, "--model", str(model), "--output_file", str(out_wav)],
        input=text.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0 or not out_wav.exists():
        raise RuntimeError(f"piper failed for {model.name}: {proc.stderr.decode('utf-8', 'replace')[:300]}")


def convert_to_16k(src: Path, dst: Path, max_seconds: float = 4.0) -> None:
    with wave.open(str(src), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sr != 16000:
        g = int(np.gcd(sr, 16000))
        data = resample_poly(data, 16000 // g, sr // g).astype(np.float32)
    max_n = int(max_seconds * 16000)
    if len(data) > max_n:
        data = data[:max_n]
    # Normalise peak to -3 dBFS for consistent levels.
    peak = float(np.max(np.abs(data))) or 1.0
    data = data / peak * 0.7
    pcm = np.clip(data * 32767.0, -32768, 32767).astype("<i2")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())


def add_noise(src: Path, dst: Path, snr_db: float = 15.0) -> None:
    with wave.open(str(src), "rb") as wf:
        sr = wf.getframerate()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    rng = np.random.default_rng(7)
    sig_power = float(np.mean(data**2)) or 1e-6
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noisy = data + rng.normal(0.0, np.sqrt(noise_power), size=len(data)).astype(np.float32)
    peak = float(np.max(np.abs(noisy))) or 1.0
    noisy = noisy / peak * 0.7
    pcm = np.clip(noisy * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices-dir", required=True, help="Folder containing <voice>.onnx files")
    ap.add_argument("--piper-bin", default="piper")
    args = ap.parse_args()
    voices_dir = Path(args.voices_dir)
    piper_bin = shutil.which(args.piper_bin) or args.piper_bin

    refs_root = SAMPLES / "refs"
    tests_root = SAMPLES / "tests"
    if refs_root.exists():
        shutil.rmtree(refs_root)
    if tests_root.exists():
        shutil.rmtree(tests_root)
    refs_root.mkdir(parents=True)
    tests_root.mkdir(parents=True)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for char, texts in REFS.items():
            model = voices_dir / f"{VOICES[char]}.onnx"
            for i, text in enumerate(texts, start=1):
                raw = tmp / f"{char}_ref{i}.wav"
                synth(piper_bin, model, text, raw)
                convert_to_16k(raw, refs_root / char / f"{char}_ref{i}.wav")
        for char, texts in TESTS.items():
            model = voices_dir / f"{VOICES[char]}.onnx"
            for i, text in enumerate(texts, start=1):
                raw = tmp / f"{char}_test{i}.wav"
                synth(piper_bin, model, text, raw)
                convert_to_16k(raw, tests_root / f"{char}_test{i}.wav")
        # Short clip (< 2 s) and noisy clip derived from Mira's first test clip.
        raw = tmp / "Mira_short.wav"
        synth(piper_bin, voices_dir / f"{VOICES['Mira']}.onnx", SHORT_TEXT, raw)
        convert_to_16k(raw, tests_root / "Mira_short.wav", max_seconds=1.9)
        add_noise(tests_root / "Mira_test1.wav", tests_root / "Mira_noisy.wav", snr_db=15.0)

    print(f"samples written to {SAMPLES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
