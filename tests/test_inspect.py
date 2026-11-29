from __future__ import annotations

import hashlib
import json

import pytest

from cinema_os.inspect import inspect_media


def test_inspect_reports_basic_file_metadata(tmp_path):
    media = tmp_path / "scene.MOV"
    media.write_bytes(b"sample media bytes")

    result = inspect_media(media, ffprobe_path="definitely-not-a-real-ffprobe")

    assert result["file"]["name"] == "scene.MOV"
    assert result["file"]["extension"] == ".mov"
    assert result["file"]["size_bytes"] == len(b"sample media bytes")
    assert result["technical_probe"]["status"] == "unavailable"


def test_inspect_can_calculate_sha256(tmp_path):
    media = tmp_path / "frame.jpg"
    content = b"image placeholder"
    media.write_bytes(content)

    result = inspect_media(media, include_hash=True, ffprobe_path="missing-ffprobe")

    assert result["file"]["sha256"] == hashlib.sha256(content).hexdigest()


def test_inspect_rejects_missing_paths(tmp_path):
    with pytest.raises(FileNotFoundError):
        inspect_media(tmp_path / "does-not-exist.mov")


def test_inspect_rejects_directories(tmp_path):
    with pytest.raises(ValueError):
        inspect_media(tmp_path)
