import sys
from pathlib import Path

import numpy as np
import pytest
from skimage.io import imread

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from prepare_dataset import boxes_by_frame, export_video, split_videos, to_yolo

SHOE = 14
INSTANCES = {
    "category": np.array([SHOE, 9, SHOE]),
    "bbox_frames": [np.array([0, 2]), np.array([0, 1]), np.array([2])],
    "bboxes": [
        np.array([[0.1, 0.2, 0.3, 0.6], [0.0, 0.0, 0.5, 0.5]]),
        np.array([[0.0, 0.0, 1.0, 1.0]] * 2),
        np.array([[0.5, 0.5, 1.0, 1.0]]),
    ],
}


def test_split_is_reproducible_and_covers_every_video():
    ids = [f"v{i}" for i in range(30)]
    split = split_videos(ids, seed=1)
    assert split == split_videos(reversed(ids), seed=1)
    assert set(split) == set(ids)
    values = list(split.values())
    assert [values.count(s) for s in ("train", "valid", "test")] == [18, 6, 6]


def test_to_yolo_reorders_axes_and_clips():
    assert to_yolo([0.1, 0.2, 0.3, 0.6]) == pytest.approx((0.4, 0.2, 0.4, 0.2))
    assert to_yolo([-0.5, 0, 0.5, 2]) == pytest.approx((0.5, 0.25, 1, 0.5))


def test_boxes_by_frame_keeps_only_the_category():
    frames = boxes_by_frame(INSTANCES, SHOE)
    assert {frame: len(boxes) for frame, boxes in frames.items()} == {0: 1, 2: 2}


def test_export_video_writes_matching_images_and_labels(tmp_path):
    for kind in ("images", "labels"):
        (tmp_path / "train" / kind).mkdir(parents=True)
    video = {"video": np.full((3, 16, 16, 3), 128, np.uint8), "instances": INSTANCES}
    assert export_video(video, "clip", "train", tmp_path, SHOE, size=32, sigma=1) == 2
    assert imread(tmp_path / "train/images/clip_000.png").shape == (32, 32, 3)
    assert len((tmp_path / "train/labels/clip_002.txt").read_text().splitlines()) == 2
    assert not (tmp_path / "train/images/clip_001.png").exists()
