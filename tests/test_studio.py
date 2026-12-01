from __future__ import annotations

from pathlib import Path

import pytest

import cinema_os.studio as studio


def test_run_pipeline_quick_scan_calls_only_base_and_sequence(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"placeholder")
    calls = []

    def fake_base(path, **kwargs):
        calls.append(("base", Path(path).name))
        return {
            "input": {"file_name": Path(path).name},
            "shot_detection": {"shots": []},
        }

    def fake_sequence(base, **kwargs):
        calls.append(("sequence", sorted(kwargs)))
        return {"schema_version": "test"}

    monkeypatch.setattr(studio, "analyze_video", fake_base)
    monkeypatch.setattr(studio, "PRESETS", {
        "Quick scan": {
            "camera": False, "objects": False, "lighting": False,
            "sequence": True, "description": "test",
        }
    })
    monkeypatch.setattr("cinema_os.sequence.build_sequence_report", fake_sequence)

    stages = []
    result = studio.run_pipeline(video, preset="Quick scan", progress_callback=stages.append)

    assert [item[0] for item in calls] == ["base", "sequence"]
    assert result["studio_run"]["execution"] == "local"
    assert result["studio_run"]["layers_enabled"]["object_detection"] is False
    assert stages[-1] == "Analysis finished."


def test_run_pipeline_rejects_unknown_preset(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="Unknown analysis preset"):
        studio.run_pipeline(video, preset="Imaginary mode")


def test_run_pipeline_rejects_missing_video(tmp_path):
    with pytest.raises(FileNotFoundError):
        studio.run_pipeline(tmp_path / "missing.mp4")
