#!/usr/bin/env python

"""Tests for ``slice_features`` (v3 -> v3 dimension slicing)."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.dataset_tools import slice_features  # noqa: E402

ACTION_NAMES = ["a0", "a1", "a2", "a3", "a4", "a5"]
STATE_NAMES = ["s0", "s1", "s2", "s3"]


@pytest.fixture
def named_dataset(tmp_path, empty_lerobot_dataset_factory):
    """Small dataset whose action/state features carry joint names."""
    features = {
        "action": {"dtype": "float32", "shape": (6,), "names": list(ACTION_NAMES)},
        "observation.state": {"dtype": "float32", "shape": (4,), "names": list(STATE_NAMES)},
    }
    dataset = empty_lerobot_dataset_factory(root=tmp_path / "src", features=features)

    rng = np.random.default_rng(0)
    for ep_idx in range(3):
        for _ in range(8):
            dataset.add_frame(
                {
                    "action": rng.standard_normal(6).astype(np.float32),
                    "observation.state": rng.standard_normal(4).astype(np.float32),
                    "task": f"task_{ep_idx % 2}",
                }
            )
        dataset.save_episode()
    dataset.finalize()
    return dataset


def _snapshot(root: Path) -> dict[str, str]:
    """Hash every file under root (used to prove the source is untouched)."""
    out = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        out[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _frames(dataset, key: str) -> np.ndarray:
    return np.stack([np.asarray(row[key]) for row in dataset.hf_dataset.with_format("numpy")])


def test_slice_by_names_shapes_and_values(named_dataset, tmp_path):
    src_before = _snapshot(named_dataset.root)
    src_action = _frames(named_dataset, "action")
    src_state = _frames(named_dataset, "observation.state")

    sliced = slice_features(
        named_dataset,
        slices={
            "action": {"names": ["a1", "a4"]},
            "observation.state": {"names": ["s3", "s0"]},
        },
        output_dir=tmp_path / "dst",
        repo_id="sliced",
    )

    assert list(sliced.meta.features["action"]["shape"]) == [2]
    assert sliced.meta.features["action"]["names"] == ["a1", "a4"]
    assert list(sliced.meta.features["observation.state"]["shape"]) == [2]
    assert sliced.meta.features["observation.state"]["names"] == ["s3", "s0"]

    np.testing.assert_array_equal(_frames(sliced, "action"), src_action[:, [1, 4]])
    np.testing.assert_array_equal(_frames(sliced, "observation.state"), src_state[:, [3, 0]])

    assert sliced.meta.total_episodes == named_dataset.meta.total_episodes
    assert sliced.meta.total_frames == named_dataset.meta.total_frames
    assert len(sliced) == len(named_dataset)

    # source untouched (non-destructive)
    assert _snapshot(named_dataset.root) == src_before


def test_slice_by_indices_matches_names(named_dataset, tmp_path):
    by_idx = slice_features(
        named_dataset,
        slices={"action": {"indices": [5, 2, 0]}},
        output_dir=tmp_path / "by_idx",
        repo_id="by_idx",
    )
    by_name = slice_features(
        named_dataset,
        slices={"action": {"names": ["a5", "a2", "a0"]}},
        output_dir=tmp_path / "by_name",
        repo_id="by_name",
    )

    assert by_idx.meta.features["action"]["names"] == ["a5", "a2", "a0"]
    np.testing.assert_array_equal(_frames(by_idx, "action"), _frames(by_name, "action"))
    # feature not listed in slices is copied unchanged
    assert list(by_idx.meta.features["observation.state"]["shape"]) == [4]
    np.testing.assert_array_equal(
        _frames(by_idx, "observation.state"), _frames(named_dataset, "observation.state")
    )


def test_slice_recomputes_stats_and_keeps_other_stats(named_dataset, tmp_path):
    sliced = slice_features(
        named_dataset,
        slices={
            "action": {"names": ["a1", "a4"]},
            "observation.state": {"indices": [0]},
        },
        output_dir=tmp_path / "stats",
        repo_id="stats",
    )
    stats = sliced.meta.stats
    assert stats is not None

    for key, src_key, idx in (
        ("action", "action", [1, 4]),
        ("observation.state", "observation.state", [0]),
    ):
        values = _frames(named_dataset, src_key)[:, idx]
        assert np.asarray(stats[key]["mean"]).shape == (len(idx),)
        # LeRobot 约定：count 为总帧数（不分维），形状 (1,)
        assert np.asarray(stats[key]["count"]).reshape(-1).tolist() == [sliced.meta.total_frames]
        np.testing.assert_allclose(stats[key]["mean"], values.mean(axis=0), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(stats[key]["min"], values.min(axis=0), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(stats[key]["max"], values.max(axis=0), rtol=1e-4, atol=1e-4)

    # meta / index stats carried over from the source dataset
    for key in ("episode_index", "frame_index", "index", "task_index", "timestamp"):
        if key in named_dataset.meta.stats:
            assert key in stats, f"source stat '{key}' was dropped"
            assert np.asarray(stats[key]["mean"]).shape == np.asarray(
                named_dataset.meta.stats[key]["mean"]
            ).shape


def test_slice_defaults_repo_id_and_rejects_empty(named_dataset, tmp_path):
    with pytest.raises(ValueError, match="at least one feature"):
        slice_features(named_dataset, slices={}, output_dir=tmp_path / "x", repo_id="x")


def test_slice_default_repo_id(named_dataset, tmp_path):
    sliced = slice_features(
        named_dataset,
        slices={"action": {"indices": [0]}},
        output_dir=tmp_path / "default_id",
    )
    assert sliced.repo_id.endswith("_sliced")


@pytest.mark.parametrize(
    ("slices", "match"),
    [
        ({"missing": {"indices": [0]}}, "not found"),
        ({"action": {"names": ["a1"], "indices": [1]}}, "exactly one"),
        ({"action": {"names": ["nope"]}}, "not found in feature"),
        ({"action": {"indices": [6]}}, "out of range"),
        ({"action": {"indices": [-1]}}, "out of range"),
        ({"action": {"indices": [1, 1]}}, "Duplicate indices"),
        ({"action": {"names": ["a0", "a0"]}}, "Duplicate names"),
        ({"action": {}}, "exactly one"),
        ({"action": {"indices": []}}, "non-empty"),
        ({"action": {"other": 1}}, "Unknown key"),
    ],
)
def test_slice_spec_validation(named_dataset, tmp_path, slices, match):
    with pytest.raises(ValueError, match=match):
        slice_features(named_dataset, slices=slices, output_dir=tmp_path / "bad", repo_id="bad")


def test_slice_rejects_non_vector_feature(named_dataset, tmp_path):
    # inject schema-only entries (no data needed: validation happens before copying)
    named_dataset.meta.features["observation.images.top"] = {
        "dtype": "video",
        "shape": (3, 8, 8),
        "names": None,
    }
    named_dataset.meta.features["weird_2d"] = {"dtype": "float32", "shape": (2, 2), "names": None}

    with pytest.raises(ValueError, match="not a numeric vector"):
        slice_features(
            named_dataset,
            slices={"observation.images.top": {"indices": [0]}},
            output_dir=tmp_path / "bad_img",
            repo_id="bad_img",
        )
    with pytest.raises(ValueError, match="must be 1-D"):
        slice_features(
            named_dataset,
            slices={"weird_2d": {"indices": [0]}},
            output_dir=tmp_path / "bad_2d",
            repo_id="bad_2d",
        )
    with pytest.raises(ValueError, match="no 'names' metadata"):
        # a feature without names cannot be sliced by names
        named_dataset.meta.features["action"] = {
            "dtype": "float32",
            "shape": (6,),
            "names": None,
        }
        slice_features(
            named_dataset,
            slices={"action": {"names": ["a0"]}},
            output_dir=tmp_path / "bad_names",
            repo_id="bad_names",
        )
