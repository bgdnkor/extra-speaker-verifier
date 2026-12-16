"""Hand-crafted speaker features: MFCC statistics, pitch and spectral shape.

No pretrained weights are used.  Everything is plain NumPy/SciPy DSP so the
tool runs offline on an ordinary CPU and the licence is clean (MIT).

Plain-language summary of the feature vector:
  * Each 25 ms frame is turned into mel-frequency cepstral coefficients
    (MFCCs) that describe the shape of the vocal-tract spectrum.
  * Cepstral mean normalisation subtracts the clip's average MFCC, which
    removes most of the fixed microphone/channel colouring.
  * We keep the mean and standard deviation of the MFCCs and of their
    first-order deltas (how the spectrum moves over time).
  * We add mean/std of log-mel band energies (coarse vocal-tract envelope),
    plus prosody/voice-quality cues: median log-F0 (pitch), its spread,
    voiced fraction, spectral centroid and spectral flatness.
  * A light band-pass (80-3800 Hz) and spectral subtraction reduce rumble
    and stationary hiss before the features are computed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import dct
from scipy.signal import butter, sosfiltfilt

from .audio import FRAME_MS, HOP_MS, Clip, frame_signal, trim_silence
from .errors import SilentClipError

N_MFCC = 20  # c1..c20; c0 (frame energy) is dropped as noise-sensitive
N_MELS = 26
PRE_EMPHASIS = 0.97
F0_MIN = 60.0
F0_MAX = 400.0
LOW_SNR_DB = 20.0

# Fixed per-block weights for the feature vector.  The model later applies
# Fisher-style per-dimension weighting learned from the enrolled characters.
WEIGHTS = {
    "mfcc_mean": 1.0,
    "mfcc_std": 0.7,
    "delta_mean": 0.6,
    "delta_std": 0.5,
    "logmel_mean": 0.8,
    "logmel_std": 0.6,
    "prosody": 0.35,
    "spectral": 0.15,
}


@dataclass
class Features:
    embedding: np.ndarray  # L2-normalised view of ``raw`` (for quick cosine checks)
    raw: np.ndarray  # weighted feature vector used by the Gaussian backend
    duration_s: float
    voiced_fraction: float
    median_f0_hz: float
    snr_db: float
    n_frames: int
    warnings: list[str]


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = N_MELS) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_lo = hz_to_mel(0.0)
    mel_hi = hz_to_mel(sr / 2.0)
    mel_pts = np.linspace(mel_lo, mel_hi, n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(left, min(center, fb.shape[1])):
            fb[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, min(right, fb.shape[1])):
            fb[m - 1, k] = (right - k) / max(1, right - center)
    return fb


def _deltas(feat: np.ndarray, width: int = 2) -> np.ndarray:
    """Standard regression delta over +/- ``width`` frames."""
    n = feat.shape[0]
    if n < 2:
        return np.zeros_like(feat)
    padded = np.pad(feat, ((width, width), (0, 0)), mode="edge")
    out = np.zeros_like(feat)
    for i in range(1, width + 1):
        out += i * (padded[width + i : width + i + n] - padded[width - i : width - i + n])
    return out / (2.0 * sum(i * i for i in range(1, width + 1)))


def _pitch_track(frames: np.ndarray, sr: int, energy_gate: float) -> np.ndarray:
    """Autocorrelation F0 per frame (0 for unvoiced frames)."""
    lag_min = max(1, int(sr / F0_MAX))
    lag_max = min(frames.shape[1] - 1, int(sr / F0_MIN))
    if lag_max <= lag_min:
        return np.zeros(frames.shape[0])
    f0 = np.zeros(frames.shape[0], dtype=np.float64)
    for i, frame in enumerate(frames):
        if float(np.sqrt(np.mean(frame.astype(np.float64) ** 2))) < energy_gate:
            continue
        x = frame.astype(np.float64) - float(np.mean(frame))
        ac = np.correlate(x, x, mode="full")[len(x) - 1 :]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lag_min : lag_max + 1]
        if len(seg) == 0:
            continue
        best = int(np.argmax(seg))
        if float(seg[best]) < 0.3:
            continue
        lag = lag_min + best
        # Parabolic interpolation around the peak for a smoother F0 estimate.
        if 0 < best < len(seg) - 1:
            y0, y1, y2 = seg[best - 1], seg[best], seg[best + 1]
            denom = y0 - 2 * y1 + y2
            if abs(denom) > 1e-12:
                lag = lag + 0.5 * (y0 - y2) / denom
        f0[i] = sr / lag if lag > 0 else 0.0
    return f0


def extract_features(clip: Clip, trim: bool = True) -> Features:
    """Compute the speaker feature vector for one clip."""
    sr = clip.sample_rate
    warnings: list[str] = []
    samples = trim_silence(clip.samples, sr) if trim else clip.samples
    # Telephone-band band-pass (80-3800 Hz) removes rumble and most hiss.
    if len(samples) > 32:
        sos = butter(4, [80.0, 3800.0], btype="bandpass", fs=sr, output="sos")
        samples = sosfiltfilt(sos, samples).astype(np.float32)
    duration_s = float(len(samples)) / float(sr)
    if duration_s < 2.0:
        warnings.append("short_clip_under_2s")

    frames = frame_signal(samples, sr, FRAME_MS, HOP_MS)
    if frames.shape[0] < 3:
        raise SilentClipError(f"clip too short to analyse ({duration_s:.2f}s): {clip.source}")

    frame_energy = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    peak_energy = float(np.max(frame_energy))
    if peak_energy < 1e-4:
        raise SilentClipError(f"clip has no usable energy: {clip.source}")
    active = frame_energy >= peak_energy * 0.05
    if int(np.sum(active)) < 3:
        raise SilentClipError(f"clip has too few active frames: {clip.source}")
    frames = frames[active]

    # Pre-emphasis + windowing.
    emphasized = np.empty_like(frames)
    emphasized[:, 0] = frames[:, 0]
    emphasized[:, 1:] = frames[:, 1:] - PRE_EMPHASIS * frames[:, :-1]
    windowed = emphasized * np.hamming(frames.shape[1])[None, :]

    n_fft = 512
    spec = np.abs(np.fft.rfft(windowed, n=n_fft, axis=1)) ** 2
    # Light spectral subtraction: estimate the stationary noise floor from the
    # quietest 15% of frames and subtract it, floored at 10% of the floor.
    frame_pow = np.sum(spec, axis=1)
    order = np.argsort(frame_pow)
    n_quiet = max(1, int(0.05 * len(frame_pow)))
    quiet_idx = order[:n_quiet]
    noise_floor = np.mean(spec[quiet_idx], axis=0, keepdims=True)
    noise_pow = float(np.mean(np.sum(noise_floor, axis=1)))
    # Speech power from the louder half of frames (avoids pauses between words).
    speech_pow = float(np.mean(frame_pow[order[len(order) // 2 :]]))
    snr_db = 10.0 * np.log10(max(speech_pow - noise_pow, 1e-12) / max(noise_pow, 1e-12))
    if snr_db < LOW_SNR_DB:
        warnings.append("low_snr")
    spec = np.maximum(spec - 0.8 * noise_floor, 0.1 * noise_floor + 1e-12)

    fb = _mel_filterbank(sr, n_fft, N_MELS)
    mel = np.log(np.maximum(spec @ fb.T, 1e-10))
    mfcc = dct(mel, type=2, axis=1, norm="ortho")[:, 1 : N_MFCC + 1]
    # Cepstral mean normalisation removes fixed channel colouring.
    mfcc = mfcc - np.mean(mfcc, axis=0, keepdims=True)
    delta = _deltas(mfcc)
    # Log-mel band energies (mean/std) keep coarse vocal-tract envelope info.
    logmel = mel - np.mean(mel, axis=1, keepdims=True)

    # Pitch / prosody.
    f0 = _pitch_track(frames, sr, energy_gate=peak_energy * 0.1)
    voiced = f0 > 0
    voiced_fraction = float(np.mean(voiced))
    if np.any(voiced):
        log_f0 = np.log(f0[voiced])
        f0_median = float(np.exp(np.median(log_f0)))
        f0_std = float(np.std(log_f0))
    else:
        f0_median = 0.0
        f0_std = 0.0
        warnings.append("no_voiced_frames")
    prosody = np.array([np.log(max(f0_median, 1.0)), f0_std, voiced_fraction], dtype=np.float64)

    # Spectral shape.
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    total = np.maximum(np.sum(spec, axis=1), 1e-12)
    centroid = np.sum(spec * freqs[None, :], axis=1) / total
    flatness = np.exp(np.mean(np.log(spec + 1e-12), axis=1)) / np.mean(spec + 1e-12, axis=1)
    spectral = np.array(
        [
            float(np.mean(centroid)) / (sr / 2.0),
            float(np.std(centroid)) / (sr / 2.0),
            float(np.mean(flatness)),
            float(np.std(flatness)),
        ],
        dtype=np.float64,
    )

    blocks = {
        "mfcc_mean": np.mean(mfcc, axis=0),
        "mfcc_std": np.std(mfcc, axis=0),
        "delta_mean": np.mean(delta, axis=0),
        "delta_std": np.std(delta, axis=0),
        "logmel_mean": np.mean(logmel, axis=0),
        "logmel_std": np.std(logmel, axis=0),
        "prosody": prosody,
        "spectral": spectral,
    }
    parts = []
    for name, vec in blocks.items():
        v = np.asarray(vec, dtype=np.float64)
        norm = float(np.linalg.norm(v))
        if norm > 1e-9:
            v = v / norm
        parts.append(v * WEIGHTS[name])
    raw = np.concatenate(parts)
    emb = raw.copy()
    norm = float(np.linalg.norm(emb))
    if norm > 1e-9:
        emb = emb / norm

    return Features(
        embedding=emb,
        raw=raw,
        duration_s=duration_s,
        voiced_fraction=voiced_fraction,
        median_f0_hz=f0_median,
        snr_db=float(snr_db),
        n_frames=int(frames.shape[0]),
        warnings=warnings,
    )


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors (0.0 if either is zero)."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
