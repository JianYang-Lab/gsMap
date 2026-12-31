"""Lightweight checks shared by quick-mode and incremental report generation."""

import json
import stat
from pathlib import Path


def current_file(path: Path, *, source: Path | None = None) -> bool:
    """A derived payload must not predate its source table."""
    try:
        info = path.stat()
        return (
            stat.S_ISREG(info.st_mode)
            and info.st_size > 0
            and (source is None or info.st_mtime_ns >= source.stat().st_mtime_ns)
        )
    except OSError:
        return False


def read_manifest(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def outputs_current(directory: Path, outputs, index: str, *, signed: bool = False) -> bool:
    """Check a shard list or a mapping of shard names to size/mtime signatures."""
    if not isinstance(outputs, dict if signed else list) or index not in outputs:
        return False
    for name in outputs:
        if not isinstance(name, str) or not name.endswith(".js") or "\x00" in name:
            return False
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            return False
        try:
            info = (directory / path).stat()
        except OSError:
            return False
        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            return False
        if signed and outputs[name] != {"size": info.st_size, "mtime_ns": info.st_mtime_ns}:
            return False
    return True
