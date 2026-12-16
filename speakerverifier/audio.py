"""Audio loading and light-weight signal conditioning (stdlib + NumPy/SciPy)."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .errors import AudioLoadError, SilentClipError

TARGET_SR = 16000
FRAME_MS = 25.0
HOP_MS = 10.0


@dataclass
class Clip:
    """A mono float32 waveform in [-1, 1] at ``sample_rate``."""

    samples: np.ndarray
    sample_rate: int
    source: str

    @property
    def duration_s(self) -> float:
        return float(len(self.samples)) / float(self.sample_rate)


def load_wav(path: str | Path, target_sr: int = TARGET_SR) -> Clip:
    """Read a PCM WAV file as mono float32 and resample to ``target_sr``.

    Supports 8/16/24/32-bit integer PCM and 32-bit float WAV. Raises
    :class:`AudioLoadError` for missing, truncated or non-WAV files and
    :class:`SilentClipError` when the waveform is all zeros.
    """
    p = Path(path)
    if not p.exists():
        raise AudioLoadError(f"audio file not found: {p}")
    try:
        with wave.open(str(p), "rb") as wf:
            n_channels = wf.getnchannels()
            width = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioLoadError(f"cannot read WAV file {p}: {exc}") from exc
    if n_frames == 0 or not raw:
        raise AudioLoadError(f"WAV file has no audio frames: {p}")
    if sr <= 0 or n_channels <= 0:
        raise AudioLoadError(f"WAV file has invalid header: {p}")

    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        vals = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        vals = np.where(vals & 0x800000, vals - 0x1000000, vals)
        data = vals.astype(np.float32) / 8388608.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise AudioLoadError(f"unsupported WAV sample width {width} bytes: {p}")

    if n_channels > 1:
        usable = (len(data) // n_channels) * n_channels
        data = data[:usable].reshape(-1, n_channels).mean(axis=1)
    data = np.ascontiguousarray(data, dtype=np.float32)

    if not np.any(np.isfinite(data)):
        raise AudioLoadError(f"WAV file contains non-finite samples: {p}")
    if float(np.max(np.abs(data))) < 1e-5:
        raise SilentClipError(f"audio clip is silent (all zeros): {p}")

    if sr != target_sr:
        g = np.gcd(int(sr), int(target_sr))
        data = resample_poly(data, target_sr // g, sr // g).astype(np.float32)
        sr = target_sr

    return Clip(samples=data, sample_rate=sr, source=str(p))


def frame_signal(samples: np.ndarray, sample_rate: int, frame_ms: float = FRAME_MS, hop_ms: float = HOP_MS) -> np.ndarray:
    """Split a waveform into overlapping frames, shape ``(n_frames, frame_len)``."""
    frame_len = int(round(sample_rate * frame_ms / 1000.0))
    hop = int(round(sample_rate * hop_ms / 1000.0))
    if len(samples) < frame_len:
        padded = np.zeros(frame_len, dtype=np.float32)
        padded[: len(samples)] = samples
        return padded[None, :]
    n_frames = 1 + (len(samples) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    return samples[idx].astype(np.float32)


def trim_silence(samples: np.ndarray, sample_rate: int, rel_db: float = -35.0, pad_ms: float = 50.0) -> np.ndarray:
    """Energy-based silence trim; returns the original clip if nothing is left."""
    frame_len = int(round(sample_rate * FRAME_MS / 1000.0))
    hop = int(round(sample_rate * HOP_MS / 1000.0))
    if len(samples) < frame_len:
        return samples
    n_frames = 1 + (len(samples) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    rms = np.sqrt(np.mean(samples[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
    peak = float(np.max(rms))
    if peak <= 0:
        raise SilentClipError("audio clip has no energy after framing")
    active = np.where(rms >= peak * (10.0 ** (rel_db / 20.0)))[0]
    if len(active) == 0:
        return samples
    pad = int(round(sample_rate * pad_ms / 1000.0))
    start = max(0, int(active[0]) * hop - pad)
    end = min(len(samples), int(active[-1]) * hop + frame_len + pad)
    trimmed = samples[start:end]
    if len(trimmed) < int(0.2 * sample_rate):
        return samples
    return trimmed
