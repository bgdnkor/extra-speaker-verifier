"""Speaker Identity Verifier — offline character-voice QC (MIT)."""

from .audio import Clip, load_wav
from .errors import (
    AudioLoadError,
    ManifestError,
    ModelError,
    SilentClipError,
    SpeakerVerifierError,
)
from .features import Features, extract_features
from .model import (
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_THRESHOLD,
    DEFAULT_UNKNOWN_THRESHOLD,
    SpeakerModel,
    calibrate,
    decide,
    enroll,
    verify,
)

__all__ = [
    "AudioLoadError",
    "Clip",
    "DEFAULT_MARGIN_THRESHOLD",
    "DEFAULT_THRESHOLD",
    "DEFAULT_UNKNOWN_THRESHOLD",
    "Features",
    "ManifestError",
    "ModelError",
    "SilentClipError",
    "SpeakerModel",
    "SpeakerVerifierError",
    "calibrate",
    "decide",
    "enroll",
    "extract_features",
    "load_wav",
    "verify",
]
__version__ = "1.0.0"
