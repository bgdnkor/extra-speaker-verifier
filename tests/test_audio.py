import struct
import wave
from pathlib import Path

import numpy as np
import pytest

from speakerverifier.audio import load_wav, trim_silence
from speakerverifier.errors import AudioLoadError, SilentClipError

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def write_wav(path: Path, samples: np.ndarray, sr: int = 16000, channels: int = 1, width: int = 2) -> Path:
    if width == 2:
        pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
        raw = pcm.tobytes()
    elif width == 1:
        pcm = np.clip(samples * 127.0 + 128.0, 0, 255).astype(np.uint8)
        raw = pcm.tobytes()
    else:
        raise ValueError(width)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(sr)
        wf.writeframes(raw)
    return path


def test_load_bundled_clip():
    clip = load_wav(SAMPLES / "tests" / "Mira_test1.wav")
    assert clip.sample_rate == 16000
    assert clip.duration_s > 2.0
    assert clip.samples.ndim == 1
    assert np.max(np.abs(clip.samples)) <= 1.0


def test_load_resamples_to_16k(tmp_path):
    sr = 22050
    t = np.arange(int(sr * 0.5)) / sr
    sig = 0.4 * np.sin(2 * np.pi * 220.0 * t)
    p = write_wav(tmp_path / "tone.wav", sig, sr=sr)
    clip = load_wav(p)
    assert clip.sample_rate == 16000
    assert abs(clip.duration_s - 0.5) < 0.02


def test_load_downmixes_stereo(tmp_path):
    sr = 16000
    t = np.arange(sr) / sr
    left = 0.3 * np.sin(2 * np.pi * 200.0 * t)
    right = 0.3 * np.sin(2 * np.pi * 300.0 * t)
    interleaved = np.empty(2 * sr)
    interleaved[0::2] = left
    interleaved[1::2] = right
    p = write_wav(tmp_path / "stereo.wav", interleaved, sr=sr, channels=2)
    clip = load_wav(p)
    assert clip.samples.ndim == 1
    assert abs(clip.duration_s - 1.0) < 0.01


def test_load_8bit_pcm(tmp_path):
    sr = 16000
    t = np.arange(sr // 2) / sr
    sig = 0.5 * np.sin(2 * np.pi * 180.0 * t)
    p = write_wav(tmp_path / "8bit.wav", sig, sr=sr, width=1)
    clip = load_wav(p)
    assert clip.duration_s > 0.4


def test_missing_file_raises():
    with pytest.raises(AudioLoadError):
        load_wav("/nonexistent/clip.wav")


def test_corrupt_file_raises(tmp_path):
    p = tmp_path / "bad.wav"
    p.write_bytes(b"not a wav file at all")
    with pytest.raises(AudioLoadError):
        load_wav(p)


def test_empty_wav_raises(tmp_path):
    p = tmp_path / "empty.wav"
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"")
    with pytest.raises(AudioLoadError):
        load_wav(p)


def test_silent_clip_raises(tmp_path):
    p = write_wav(tmp_path / "silence.wav", np.zeros(16000))
    with pytest.raises(SilentClipError):
        load_wav(p)


def test_trim_silence_removes_padding():
    sr = 16000
    t = np.arange(int(0.5 * sr)) / sr
    tone = 0.5 * np.sin(2 * np.pi * 200.0 * t)
    padded = np.concatenate([np.zeros(sr), tone, np.zeros(sr)])
    trimmed = trim_silence(padded, sr)
    assert len(trimmed) < len(padded)
    assert len(trimmed) >= len(tone)


def test_trim_silence_short_clip_unchanged():
    sr = 16000
    x = np.zeros(100)
    assert len(trim_silence(x, sr)) == 100
