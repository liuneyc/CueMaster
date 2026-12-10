import json
from pathlib import Path

import yaml

from cuemaster_vision.reproducibility import (
    dependency_versions,
    hash_weights,
    sha256_file,
    summarize_group_manifest,
    summarize_imagefolder,
    summarize_yolo_dataset,
)


def test_reproducibility_helpers_hash_and_summarize_training_inputs(tmp_path: Path):
    classifier = tmp_path / "classifier"
    for split in ("train", "val", "test"):
        for label in ("cue", "1"):
            directory = classifier / split / label
            directory.mkdir(parents=True)
            (directory / f"{split}_{label}.png").write_bytes(b"image")

    summary = summarize_imagefolder(classifier, ("cue", "1"))

    assert summary["splits"]["train"]["total"] == 2
    assert summary["splits"]["val"]["classes"] == {"cue": 1, "1": 1}
    assert len(sha256_file(classifier / "train" / "cue" / "train_cue.png")) == 64
    assert "python" in dependency_versions(("numpy",))
    assert "numpy" in dependency_versions(("numpy",))


def test_yolo_and_group_summaries_include_counts_and_verify_disjoint_groups(tmp_path: Path):
    detector = tmp_path / "detector"
    for split in ("train", "val", "test"):
        (detector / "images" / split).mkdir(parents=True)
        (detector / "labels" / split).mkdir(parents=True)
        (detector / "images" / split / "scene.png").write_bytes(b"image")
        (detector / "labels" / split / "scene.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
        )
    data_yaml = detector / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "ball"},
            }
        ),
        encoding="utf-8",
    )
    groups = tmp_path / "groups.json"
    groups.write_text(
        json.dumps({"train": ["g1", "g2"], "val": ["g3"], "test": ["g4"]}),
        encoding="utf-8",
    )
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "best.pt").write_bytes(b"weights")

    dataset_summary = summarize_yolo_dataset(data_yaml)
    group_summary = summarize_group_manifest(groups)

    assert dataset_summary["splits"]["train"] == {"images": 1, "instances": 1}
    assert group_summary["disjoint"] is True
    assert group_summary["splits"] == {"train": 2, "val": 1, "test": 1}
    assert list(hash_weights(weights)) == ["best.pt"]
