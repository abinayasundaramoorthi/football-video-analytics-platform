"""Filesystem helper functions.

Centralizes path manipulation so the rest of the codebase never calls
``os.makedirs`` / ``Path.mkdir`` / file-size checks directly, keeping
behavior (and logging) consistent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from src.exceptions import ValidationError
from src.utils.logger import get_logger

logger = get_logger(__name__)


def ensure_directory(path: Path) -> Path:
    """Create ``path`` (and parents) if it does not already exist.

    Args:
        path: Directory path to ensure exists.

    Returns:
        The same path, guaranteed to exist as a directory.
    """
    path.mkdir(parents=True, exist_ok=True)
    logger.debug("Ensured directory exists: {path}", path=str(path))
    return path


def list_files(directory: Path, extensions: Iterable[str] | None = None) -> List[Path]:
    """List files in ``directory``, optionally filtered by extension.

    Args:
        directory: Directory to scan (non-recursive).
        extensions: Optional iterable of extensions (e.g. ``[".mp4", ".avi"]``).
            Matching is case-insensitive. If ``None``, all files are returned.

    Returns:
        Sorted list of matching file paths.

    Raises:
        ValidationError: If ``directory`` does not exist or is not a directory.
    """
    if not directory.exists() or not directory.is_dir():
        raise ValidationError(
            f"Directory does not exist: {directory}",
            details={"path": str(directory)},
        )

    normalized_extensions = (
        {ext.lower() for ext in extensions} if extensions is not None else None
    )

    files = [
        entry
        for entry in sorted(directory.iterdir())
        if entry.is_file()
        and (normalized_extensions is None or entry.suffix.lower() in normalized_extensions)
    ]
    return files


def file_size_mb(path: Path) -> float:
    """Return the size of a file in megabytes (base-2 MiB, rounded to 2dp).

    Args:
        path: File path.

    Returns:
        File size in MiB.

    Raises:
        ValidationError: If the file does not exist.
    """
    if not path.is_file():
        raise ValidationError(
            f"File does not exist: {path}",
            details={"path": str(path)},
        )
    return round(path.stat().st_size / (1024 * 1024), 2)


def safe_filename(filename: str) -> str:
    """Sanitize a filename by stripping unsafe path components.

    Args:
        filename: Raw, possibly user-supplied filename.

    Returns:
        A filename safe to join onto a trusted base directory (no path
        traversal components).
    """
    return Path(filename).name
