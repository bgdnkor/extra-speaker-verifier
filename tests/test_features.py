from pathlib import Path

import numpy as np
import pytest

from speakerverifier.audio import Clip, load_wav
from speakerverifier.errors import SilentClipError
from speakerverifier.features import cosine, extract_features

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_feature_dimension_and_normalisation():
    feats = extract_features(load_wav(SAMPLES / "tests" / "Mira_test1.wav"))
    assert feats.raw.ndim == 1
    assert len(feats.raw) == len(feats.embedding)
    assert abs(float(np.linalg.norm(feats.embedding)) - 1.0) < 1e-6
    assert feats.duration_s > 2.0
    assert feats.n_frames > 10
    assert feats.warnings == []


def test_features_are_deterministic():
    clip = load_wav(SAMPLES / "tests" / "Taro_test1.wav")
    a = extract_features(clip).raw
    b = extract_features(clip).raw
    assert np.allclose(a, b)


def test_male_voice_has_lower_pitch_than_female():
    taro = extract_features(load_wav(SAMPLES / "tests" / "Taro_test1.wav"))
    mira = extract_features(load_wav(SAMPLES / "tests" / "Mira_test1.wav"))
    assert 80.0 < taro.median_f0_hz < 170.0
    assert 150.0 < mira.median_f0_hz < 260.0
    assert taro.median_f0_hz < mira.median_f0_hz


def test_short_clip_warns_but_does_not_crash():
    feats = extract_features(load_wav(SAMPLES / "tests" / "Mira_short.wav"))
    assert "short_clip_under_2s" in feats.warnings
    assert feats.duration_s < 2.0
    assert np.all(np.isfinite(feats.raw))


def test_noisy_clip_warns_low_snr():
    clean = extract_features(load_wav(SAMPLES / "tests" / "Mira_test1.wav"))
    noisy = extract_features(load_wav(SAMPLES / "tests" / "Mira_noisy.wav"))
    assert "low_snr" in noisy.warnings
    assert noisy.snr_db < clean.snr_db


def test_silent_clip_raises():
    clip = Clip(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000, source="silence")
    with pytest.raises(SilentClipError):
        extract_features(clip)


def test_too_short_clip_raises():
    clip = Clip(samples=np.ones(100, dtype=np.float32) * 0.1, sample_rate=16000, source="tiny")
    with pytest.raises(SilentClipError):
        extract_features(clip)


def test_cosine_bounds():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    assert cosine(a, b) == 0.0
    assert abs(cosine(a, a) - 1.0) < 1e-9
    assert cosine(a, np.zeros(3)) == 0.0
