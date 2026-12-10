import json
from pathlib import Path
import subprocess
import sys

import pytest

from cuemaster_vision.annotations import convert_annotation_payload


def annotation_payload() -> dict:
    return {
        "scene_id": "scene-01",
        "group_id": "person_device_session",
        "image": "images/scene-01.jpg",
        "image_size": {"width": 100, "height": 50},
        "table_corners": {
            "top_left": {"x": 0, "y": 0},
            "top_right": {"x": 99, "y": 0},
            "bottom_right": {"x": 99, "y": 49},
            "bottom_left": {"x": 0, "y": 49},
        },
        "balls": [
            {
                "id": "cue",
                "center": {"x": 49.5, "y": 24.5},
                "bbox": {"x_min": 40, "y_min": 20, "x_max": 60, "y_max": 30},
                "readable": True,
            }
        ],
    }


def test_original_pixel_annotation_converts_to_canonical_evaluation_layout():
    converted = convert_annotation_payload(annotation_payload(), output_size=(100, 50))

    assert converted["schema_version"] == "1.0"
    assert converted["coordinate_system"] == "normalized_bottom_left"
    assert converted["source_coordinate_system"] == "original_image_pixels"
    assert converted["group_id"] == "person_device_session"
    ball = converted["balls"][0]
    assert ball["id"] == "cue"
    assert ball["x"] == pytest.approx(0.5)
    assert ball["y"] == pytest.approx(0.5)
    assert ball["bbox"]["x_min"] == pytest.approx(40.0)
    assert ball["bbox"]["y_min"] == pytest.approx(20.0)
    assert converted["bbox_coordinate_system"] == "rectified_pixels"


def test_prepare_ground_truth_cli_converts_directory(tmp_path: Path):
    annotations = tmp_path / "annotations"
    output = tmp_path / "ground-truth"
    annotations.mkdir()
    (annotations / "scene-01.json").write_text(
        json.dumps(annotation_payload()), encoding="utf-8"
    )

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/prepare_ground_truth.py",
            "--annotations",
            str(annotations),
            "--output",
            str(output),
            "--width",
            "100",
            "--height",
            "50",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Converted 1 annotation" in completed.stdout
    converted = json.loads((output / "scene-01.json").read_text(encoding="utf-8"))
    assert converted["balls"][0]["x"] == pytest.approx(0.5)


def test_annotation_converter_rejects_unknown_ball_id():
    payload = annotation_payload()
    payload["balls"][0]["id"] = "15"

    with pytest.raises(ValueError, match="unsupported ball id"):
        convert_annotation_payload(payload, output_size=(100, 50))
