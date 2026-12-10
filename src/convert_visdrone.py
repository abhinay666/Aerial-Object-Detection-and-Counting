"""Convert VisDrone2019-DET annotations into Ultralytics YOLO format.

VisDrone2019-DET annotation format (per line):
    bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion

YOLO label format (per line):
    class_id center_x center_y width height   (all normalized to [0, 1])
"""

import argparse
import random
import shutil
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

# VisDrone2019-DET categories 1..10 map to YOLO class IDs 0..9.
# Category 0 ("ignored regions") and category 11 ("others") are excluded.
DEFAULT_CONFIG_PATH = Path("configs/visdrone.yaml")

SPLITS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test-dev": "VisDrone2019-DET-test-dev",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args():
    """Parse command-line arguments so the script works on any local clone."""
    parser = argparse.ArgumentParser(
        description="Convert VisDrone2019-DET dataset to YOLO detection format."
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("Datasets"),
        help="Path to raw VisDrone2019-DET folder containing the split directories.",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("data/visdrone_yolo"),
        help="Destination folder for the converted YOLO dataset.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to dataset YAML containing the canonical class names.",
    )
    parser.add_argument(
        "--sanity-check",
        type=int,
        default=5,
        help="Number of random val images to draw boxes on for visual verification (0 to skip).",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=Path("reports/sanity_check"),
        help="Folder where sanity-check preview images are saved.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when picking sanity-check images.",
    )
    return parser.parse_args()


def load_class_names(config_path):
    """Read class names from configs/visdrone.yaml so all scripts share one source of truth."""
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    names = config["names"]
    if isinstance(names, dict):
        return [names[idx] for idx in sorted(names.keys())]
    return list(names)


def make_empty_stats():
    """Create a fresh counter dictionary to track images, kept boxes, and skip reasons."""
    return {
        "images_processed": 0,
        "empty_label_files": 0,
        "boxes_kept": 0,
        "skipped_ignored_region": 0,
        "skipped_score_zero": 0,
        "skipped_others": 0,
        "skipped_invalid_box": 0,
        "skipped_malformed": 0,
    }


def find_split_dirs(src_dir, folder_name):
    """Locate images/ and annotations/ for a split, handling nested unzip folders."""
    direct_root = src_dir / folder_name
    nested_root = src_dir / folder_name / folder_name

    for candidate in (direct_root, nested_root):
        images_dir = candidate / "images"
        annotations_dir = candidate / "annotations"
        if images_dir.is_dir() and annotations_dir.is_dir():
            return images_dir, annotations_dir

    return None, None


def convert_box_to_yolo(left, top, width, height, img_w, img_h):
    """Convert top-left pixel box to clamped normalized YOLO (cx, cy, w, h).

    Clamping ensures boxes clipped at the image border stay inside [0, 1],
    and boxes with zero or negative area are rejected.
    """
    if width <= 0 or height <= 0 or img_w <= 0 or img_h <= 0:
        return None

    x1 = max(0.0, float(left))
    y1 = max(0.0, float(top))
    x2 = min(float(img_w), float(left + width))
    y2 = min(float(img_h), float(top + height))

    clamped_w = x2 - x1
    clamped_h = y2 - y1
    if clamped_w <= 0.0 or clamped_h <= 0.0:
        return None

    cx = ((x1 + x2) / 2.0) / img_w
    cy = ((y1 + y2) / 2.0) / img_h
    nw = clamped_w / img_w
    nh = clamped_h / img_h

    # Guard against tiny floating-point overshoot outside [0, 1].
    cx = min(1.0, max(0.0, cx))
    cy = min(1.0, max(0.0, cy))
    nw = min(1.0, max(0.0, nw))
    nh = min(1.0, max(0.0, nh))

    if nw <= 0.0 or nh <= 0.0:
        return None

    return cx, cy, nw, nh


def convert_annotation_file(ann_path, img_w, img_h, label_out_path, stats):
    """Filter VisDrone boxes in one file and write its corresponding YOLO label file."""
    yolo_lines = []

    if ann_path.is_file():
        text = ann_path.read_text(encoding="utf-8")
        for raw_line in text.splitlines():
            line = raw_line.strip().rstrip(",")
            if not line:
                continue

            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 8:
                stats["skipped_malformed"] += 1
                continue

            try:
                left = int(parts[0])
                top = int(parts[1])
                width = int(parts[2])
                height = int(parts[3])
                score = int(parts[4])
                category = int(parts[5])
            except ValueError:
                stats["skipped_malformed"] += 1
                continue

            if category == 0:
                stats["skipped_ignored_region"] += 1
                continue

            if category == 11:
                stats["skipped_others"] += 1
                continue

            if score == 0:
                stats["skipped_score_zero"] += 1
                continue

            if category < 1 or category > 10:
                stats["skipped_malformed"] += 1
                continue

            yolo_box = convert_box_to_yolo(left, top, width, height, img_w, img_h)
            if yolo_box is None:
                stats["skipped_invalid_box"] += 1
                continue

            class_id = category - 1
            cx, cy, nw, nh = yolo_box
            yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            stats["boxes_kept"] += 1

    # Always write the label file (empty if no valid boxes) so YOLO treats it as background.
    content = "\n".join(yolo_lines)
    if yolo_lines:
        content += "\n"
    else:
        stats["empty_label_files"] += 1

    label_out_path.write_text(content, encoding="utf-8")


def process_split(src_dir, dst_dir, split_name, raw_folder_name):
    """Convert all images and labels for a single VisDrone split."""
    stats = make_empty_stats()
    images_dir, annotations_dir = find_split_dirs(src_dir, raw_folder_name)
    if images_dir is None:
        print(f"[WARN] Split '{split_name}' not found under {src_dir / raw_folder_name}; skipping.")
        return stats

    out_images_dir = dst_dir / "images" / split_name
    out_labels_dir = dst_dir / "labels" / split_name
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    for img_path in image_files:
        with Image.open(img_path) as img:
            img_w, img_h = img.size

        dst_img_path = out_images_dir / img_path.name
        shutil.copy2(img_path, dst_img_path)

        ann_path = annotations_dir / f"{img_path.stem}.txt"
        label_out_path = out_labels_dir / f"{img_path.stem}.txt"
        convert_annotation_file(ann_path, img_w, img_h, label_out_path, stats)
        stats["images_processed"] += 1

    return stats


def draw_sanity_check(dst_dir, split_name, num_samples, out_dir, seed, class_names):
    """Draw converted YOLO boxes onto random images so alignment can be verified visually."""
    if num_samples <= 0:
        return

    images_dir = dst_dir / "images" / split_name
    labels_dir = dst_dir / "labels" / split_name
    if not images_dir.is_dir():
        return

    image_files = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        return

    rng = random.Random(seed)
    chosen = rng.sample(image_files, min(num_samples, len(image_files)))
    out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in chosen:
        label_path = labels_dir / f"{img_path.stem}.txt"
        with Image.open(img_path) as img:
            canvas = img.convert("RGB")
        img_w, img_h = canvas.size
        draw = ImageDraw.Draw(canvas)

        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_id = int(parts[0])
                cx, cy, nw, nh = (float(v) for v in parts[1:])

                box_w = nw * img_w
                box_h = nh * img_h
                x1 = (cx * img_w) - (box_w / 2.0)
                y1 = (cy * img_h) - (box_h / 2.0)
                x2 = x1 + box_w
                y2 = y1 + box_h

                label = class_names[class_id] if 0 <= class_id < len(class_names) else str(class_id)
                draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)
                draw.text((x1 + 2, max(0.0, y1 - 12)), label, fill="yellow")

        canvas.save(out_dir / f"{split_name}_{img_path.name}")

    print(f"Saved {len(chosen)} sanity-check image(s) to {out_dir}")


def print_summary(all_stats):
    """Print per-split and total conversion counts for verification."""
    total = make_empty_stats()
    print("\n=== VisDrone -> YOLO Conversion Summary ===")
    for split_name, stats in all_stats.items():
        skipped_total = (
            stats["skipped_ignored_region"]
            + stats["skipped_score_zero"]
            + stats["skipped_others"]
            + stats["skipped_invalid_box"]
            + stats["skipped_malformed"]
        )
        print(
            f"[{split_name}] images: {stats['images_processed']} "
            f"(empty labels: {stats['empty_label_files']}) | "
            f"kept: {stats['boxes_kept']} | skipped: {skipped_total} "
            f"(cat0_ignored={stats['skipped_ignored_region']}, "
            f"score0={stats['skipped_score_zero']}, "
            f"cat11_others={stats['skipped_others']}, "
            f"invalid_box={stats['skipped_invalid_box']}, "
            f"malformed={stats['skipped_malformed']})"
        )
        for key in total:
            total[key] += stats[key]

    total_skipped = (
        total["skipped_ignored_region"]
        + total["skipped_score_zero"]
        + total["skipped_others"]
        + total["skipped_invalid_box"]
        + total["skipped_malformed"]
    )
    print(
        f"[TOTAL] images: {total['images_processed']} "
        f"(empty labels: {total['empty_label_files']}) | "
        f"kept: {total['boxes_kept']} | skipped: {total_skipped}\n"
    )


def main():
    """Run conversion for train, val, and test-dev splits and generate sanity previews."""
    args = parse_args()
    class_names = load_class_names(args.config)
    all_stats = {}

    for split_name, raw_folder_name in SPLITS.items():
        print(f"Processing split '{split_name}' from {args.src / raw_folder_name}...")
        all_stats[split_name] = process_split(args.src, args.dst, split_name, raw_folder_name)

    print_summary(all_stats)
    draw_sanity_check(args.dst, "val", args.sanity_check, args.preview_dir, args.seed, class_names)


if __name__ == "__main__":
    main()
