"""Export one object category from the project's TFDS videos as a YOLO dataset.

Splits are made by video, not by frame: neighbouring frames of a clip are nearly
identical, so a frame-level split leaks training images into validation and test.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import yaml
from skimage.filters import gaussian
from skimage.io import imsave
from skimage.transform import resize
from skimage.util import img_as_ubyte

SUBSETS = ("fixed_random_rotate", "linear_movement_rotate", "rotation_rotate")
CATEGORIES = (
    "Action Figures", "Bag", "Board Games", "Bottles and Cans and Cups", "Camera",
    "Car Seat", "Consumer Goods", "Hat", "Headphones", "Keyboard", "Legos",
    "Media Cases", "Mouse", "None", "Shoe", "Stuffed Toys", "Toys", "Blocker",
)  # fmt: skip


def split_videos(video_ids, val_fraction=0.2, test_fraction=0.2, seed=0):
    """Assign whole videos to train/valid/test, returning {video_id: split}."""
    ids = sorted(video_ids)
    random.Random(seed).shuffle(ids)
    n_test = round(len(ids) * test_fraction)
    n_val = round(len(ids) * val_fraction)
    return {
        video_id: "test" if i < n_test else "valid" if i < n_test + n_val else "train"
        for i, video_id in enumerate(ids)
    }


def to_yolo(box):
    """Convert a normalized (y_min, x_min, y_max, x_max) box to (xc, yc, w, h)."""
    y_min, x_min, y_max, x_max = np.clip(np.asarray(box, dtype=float), 0, 1)
    return (x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min


def boxes_by_frame(instances, category):
    """Return {frame index: [YOLO boxes]} for every instance of `category`."""
    frames = {}
    for i, instance_category in enumerate(np.asarray(instances["category"])):
        if instance_category != category:
            continue
        frame_ids = np.asarray(instances["bbox_frames"][i])
        for frame, box in zip(frame_ids, np.asarray(instances["bboxes"][i])):
            yolo_box = to_yolo(box)
            if yolo_box[2] > 0 and yolo_box[3] > 0:
                frames.setdefault(int(frame), []).append(yolo_box)
    return frames


def preprocess(image, size, sigma):
    """Resize to size x size and blur, as in the notebook. 0 disables either step."""
    image = np.asarray(image) / 255.0
    if size:
        image = resize(image, (size, size), mode="reflect")
    if sigma:
        image = gaussian(image, sigma=sigma, channel_axis=-1)
    return img_as_ubyte(np.clip(image, 0, 1))


def export_video(video, name, split, out, category, size, sigma):
    """Write the frames of one video that contain `category`; return their count."""
    frames = boxes_by_frame(video["instances"], category)
    for frame, boxes in sorted(frames.items()):
        stem = f"{name}_{frame:03d}"
        image = preprocess(video["video"][frame], size, sigma)
        imsave(out / split / "images" / f"{stem}.png", image, check_contrast=False)
        lines = ("0 " + " ".join(f"{v:.6f}" for v in box) for box in boxes)
        (out / split / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    return len(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="TFDS data_dir holding elg7186_projectdata")
    parser.add_argument("--out", type=Path, default=Path("datasets/shoe"))
    parser.add_argument("--category", choices=CATEGORIES, default="Shoe")
    parser.add_argument("--size", type=int, default=640, help="output size in pixels, 0 keeps the original")
    parser.add_argument("--blur", type=float, default=1.0, help="Gaussian blur sigma, 0 disables it")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty; old files would mix with the new split")

    import tensorflow_datasets as tfds  # slow import, only needed here

    category = CATEGORIES.index(args.category)
    for split in ("train", "valid", "test"):
        for kind in ("images", "labels"):
            (args.out / split / kind).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "valid": 0, "test": 0}
    for subset in SUBSETS:
        dataset = tfds.load(f"elg7186_projectdata/{subset}", data_dir=args.data_dir, split="train")
        # Split only the videos that contain the category, within each subset, so that
        # every split sees every kind of motion.
        videos = {
            f"{subset}_{i:03d}": video
            for i, video in enumerate(dataset)
            if boxes_by_frame(video["instances"], category)
        }
        for name, split in split_videos(videos, seed=args.seed).items():
            counts[split] += export_video(
                videos[name], name, split, args.out, category, args.size, args.blur
            )

    config = {
        "path": args.out.resolve().as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {0: args.category.lower()},
    }
    (args.out / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Wrote {counts} images to {args.out}")


if __name__ == "__main__":
    main()
