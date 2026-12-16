"""Clear, typed errors for the speaker identity verifier."""


class SpeakerVerifierError(Exception):
    """Base error for all verifier failures."""


class AudioLoadError(SpeakerVerifierError):
    """Raised when an audio file cannot be read or is not valid PCM WAV."""


class SilentClipError(SpeakerVerifierError):
    """Raised when a clip contains no usable voiced audio."""


class ManifestError(SpeakerVerifierError):
    """Raised when a manifest is missing required columns or rows."""


class ModelError(SpeakerVerifierError):
    """Raised when a model file is missing or malformed."""
