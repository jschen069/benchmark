class PrefixCacheError(Exception):
    """Base user-facing plugin error."""


class ScenarioValidationError(PrefixCacheError):
    """Invalid scenario or source data."""


class ArtifactValidationError(PrefixCacheError):
    """Generated artifact is incomplete or inconsistent."""


class PromptRoundTripError(ArtifactValidationError):
    """Composed prompt tokens do not survive decode/re-encode."""


class RuntimeCapabilityError(PrefixCacheError):
    """The inference service cannot satisfy a required runtime capability."""

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code
