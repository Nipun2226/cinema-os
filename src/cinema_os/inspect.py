"""Local media inspection primitives.

This module deliberately does not perform AI analysis. It extracts basic file
metadata and optionally delegates technical probing to the external ffprobe
executable when available.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe_with_ffprobe(path: Path, ffprobe_path: str | None = None) -> dict[str, Any]:
    executable = ffprobe_path or shutil.which("ffprobe")
    if not executable:
        return {
            "status": "not_installed",
            "message": "ffprobe was not found. Install FFmpeg to enable technical media probing.",
        }

    command = [
        executable,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "message": "ffprobe exceeded the 30-second timeout."}
    except OSError as exc:
        return {"status": "unavailable", "message": str(exc)}

    if completed.returncode != 0:
        return {
            "status": "error",
            "message": completed.stderr.strip() or "ffprobe could not read this file.",
        }

    try:
        details = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"status": "error", "message": "ffprobe returned invalid JSON."}

    return {"status": "ok", "details": details}


def inspect_media(
    file_path: str | Path,
    *,
    include_hash: bool = False,
    ffprobe_path: str | None = None,
) -> dict[str, Any]:
    """Inspect one local file and return JSON-serializable metadata.

    Raises:
        FileNotFoundError: if the path does not exist.
        ValueError: if the path is not a regular file.
    """
    path = Path(file_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"File does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file, received a directory or special path: {path}")

    path = path.resolve()
    result: dict[str, Any] = {
        "file": {
            "name": path.name,
            "path": str(path),
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
        },
        "technical_probe": _probe_with_ffprobe(path, ffprobe_path),
        "scope_note": (
            "This command reports file metadata and optional ffprobe output only. "
            "It does not assess image quality or understand cinematic content."
        ),
    }
    if include_hash:
        result["file"]["sha256"] = _sha256(path)
    return result
