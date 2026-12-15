"""Domain-specific exceptions with user-facing failure reasons."""


class SudokuVisionError(RuntimeError):
    """Base class for expected pipeline failures."""


class ImageReadError(SudokuVisionError):
    """Raised when an input image cannot be decoded safely."""


class ImageWriteError(SudokuVisionError):
    """Raised when an intermediate image cannot be encoded or saved."""


class BoardNotFoundError(SudokuVisionError):
    """Raised when no board candidate passes geometric validation."""


class GridNotFoundError(SudokuVisionError):
    """Raised when a reliable 10-by-10 boundary geometry is unavailable."""


class RecognitionError(SudokuVisionError):
    """Raised when the configured recognizer or its templates are unavailable."""

