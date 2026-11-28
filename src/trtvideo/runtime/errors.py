"""Expected engine initialization failures, independent of the installed GPU stack."""


class EngineError(RuntimeError):
    """The runtime could not initialize the requested engine."""


class EngineLoadError(EngineError):
    """The engine could not be read, deserialized or given an execution context."""


class EngineContractError(EngineError):
    """The engine is not suitable for the static video pipeline."""
