"""Evaluate trained YOLO weights on VisDrone2019-DET val and export failure cases.

Outputs:
    - Console summary of weights path, SHA256 hash, thresholds, and metrics.
    - reports/validation_report.md with overall and per-class Precision, Recall, mAP50.
    - reports/failures/*.jpg showing Ground Truth vs Predictions side-by-side.
"""

import argparse
import hashlib
from pathlib import Path

import yaml
from PIL import Image, ImageDraw
from ultralytics import YOLO


def parse_args():
    """Parse command-line options for weights, dataset config, and thresholds."""
    parser = argparse.ArgumentParser(
        description="Validate YOLO on VisDrone val and save top failure cases."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("weights/visdrone_yolo11s_best.pt"),
        help="Path to the trained .pt weights file used in evaluation and demo.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("configs/visdrone.yaml"),
        help="Path to dataset YAML config.",
    )
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument(
        "--val-conf",
        type=float,
        default=0.001,
        help="Confidence threshold used by model.val() for PR curve and mAP.",
    )
    parser.add_argument(
        "--val-iou",
        type=float,
        default=0.60,
        help="NMS IoU threshold used during validation and prediction.",
    )
    parser.add_argument(
        "--pred-conf",
        type=float,
        default=0.25,
        help="Practical confidence threshold used when counting FP/FN failure cases.",
    )
    parser.add_argument(
        "--match-iou",
        type=float,
        default=0.50,
        help="IoU threshold to match a prediction to a ground-truth box.",
    )
    parser.add_argument(
        "--num-failures",
        type=int,
        default=5,
        help="Number of worst failure images to save in reports/failures/.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=Path("reports/validation_report.md"),
        help="Output Markdown file for validation metrics.",
    )
    parser.add_argument(
        "--failures-dir",
        type=Path,
        default=Path("reports/failures"),
        help="Folder to save side-by-side ground-truth vs prediction failure images.",
    )
    return parser.parse_args()


def compute_sha256(file_path):
    """Compute SHA256 hex digest of the weights file to verify exact model provenance."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset_info(data_yaml):
    """Read val images/labels paths and canonical class names from visdrone.yaml."""
    with data_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = Path(cfg.get("path", "."))
    val_images_dir = root / cfg["val"]
    val_labels_dir = root / cfg["val"].replace("images", "labels", 1)

    names_raw = cfg["names"]
    if isinstance(names_raw, dict):
        class_names = [names_raw[idx] for idx in sorted(names_raw.keys())]
    else:
        class_names = list(names_raw)

    return val_images_dir, val_labels_dir, class_names


def load_gt_boxes(label_path, img_w, img_h):
    """Load YOLO-format ground truth labels and convert them to pixel [x1, y1, x2, y2]."""
    boxes = []
    if not label_path.is_file():
        return boxes

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        class_id = int(parts[0])
        cx = float(parts[1]) * img_w
        cy = float(parts[2]) * img_h
        bw = float(parts[3]) * img_w
        bh = float(parts[4]) * img_h

        x1 = cx - (bw / 2.0)
        y1 = cy - (bh / 2.0)
        x2 = cx + (bw / 2.0)
        y2 = cy + (bh / 2.0)
        boxes.append({"class_id": class_id, "xyxy": [x1, y1, x2, y2]})

    return boxes


def compute_iou(box_a, box_b):
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0

    return inter_area / union_area


def count_tp_fp_fn(gt_boxes, pred_boxes, match_iou):
    """Greedily match predictions to same-class ground truth boxes to count TP, FP, FN."""
    matched_gt_indices = set()
    tp = 0
    fp = 0

    # Match highest-confidence predictions first, following standard detection eval.
    sorted_preds = sorted(pred_boxes, key=lambda p: p["conf"], reverse=True)
    for pred in sorted_preds:
        best_iou = 0.0
        best_gt_idx = -1

        for idx, gt in enumerate(gt_boxes):
            if idx in matched_gt_indices:
                continue
            if gt["class_id"] != pred["class_id"]:
                continue
            iou = compute_iou(gt["xyxy"], pred["xyxy"])
            if iou >= match_iou and iou > best_iou:
                best_iou = iou
                best_gt_idx = idx

        if best_gt_idx >= 0:
            matched_gt_indices.add(best_gt_idx)
            tp += 1
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt_indices)
    return tp, fp, fn


def draw_boxes_panel(image, boxes, class_names, title, box_color, show_conf=False):
    """Draw labeled bounding boxes and a top header banner on a copy of one image."""
    panel = image.copy()
    draw = ImageDraw.Draw(panel)

    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        cid = box["class_id"]
        label = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
        if show_conf:
            label = f"{label} {box['conf']:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=2)
        draw.text((x1 + 2, max(20.0, y1 - 12)), label, fill=box_color)

    draw.rectangle([0, 0, panel.width, 22], fill="black")
    draw.text((6, 5), title, fill="white")
    return panel


def save_side_by_side(img_path, gt_boxes, pred_boxes, class_names, stats, out_path):
    """Save Ground Truth (left) and Predictions (right) side-by-side for visual review."""
    with Image.open(img_path) as raw_img:
        base_img = raw_img.convert("RGB")

    gt_title = f"GROUND TRUTH | boxes={len(gt_boxes)}"
    pred_title = (
        f"PREDICTIONS | TP={stats['tp']} FN={stats['fn']} FP={stats['fp']}"
    )

    left_panel = draw_boxes_panel(
        base_img, gt_boxes, class_names, gt_title, box_color="lime", show_conf=False
    )
    right_panel = draw_boxes_panel(
        base_img, pred_boxes, class_names, pred_title, box_color="red", show_conf=True
    )

    combined = Image.new("RGB", (base_img.width * 2, base_img.height))
    combined.paste(left_panel, (0, 0))
    combined.paste(right_panel, (base_img.width, 0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.save(out_path)


def find_failure_cases(model, val_images_dir, val_labels_dir, class_names, args):
    """Score all val images by FP+FN errors and save side-by-side views of the worst ones."""
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = sorted(
        p for p in val_images_dir.iterdir() if p.is_file() and p.suffix.lower() in image_exts
    )

    scored_images = []
    for img_path in image_files:
        with Image.open(img_path) as img:
            img_w, img_h = img.size

        label_path = val_labels_dir / f"{img_path.stem}.txt"
        gt_boxes = load_gt_boxes(label_path, img_w, img_h)

        results = model.predict(
            source=str(img_path),
            imgsz=args.imgsz,
            conf=args.pred_conf,
            iou=args.val_iou,
            verbose=False,
        )
        pred_boxes = []
        boxes_obj = results[0].boxes
        if boxes_obj is not None and len(boxes_obj) > 0:
            xyxy_list = boxes_obj.xyxy.cpu().tolist()
            cls_list = boxes_obj.cls.cpu().tolist()
            conf_list = boxes_obj.conf.cpu().tolist()
            for xyxy, cid, conf in zip(xyxy_list, cls_list, conf_list):
                pred_boxes.append(
                    {"class_id": int(cid), "conf": float(conf), "xyxy": xyxy}
                )

        tp, fp, fn = count_tp_fp_fn(gt_boxes, pred_boxes, args.match_iou)
        scored_images.append(
            {
                "img_path": img_path,
                "gt_boxes": gt_boxes,
                "pred_boxes": pred_boxes,
                "gt_count": len(gt_boxes),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "total_errors": fp + fn,
            }
        )

    scored_images.sort(key=lambda item: item["total_errors"], reverse=True)
    top_failures = scored_images[: args.num_failures]

    saved_cases = []
    for rank, item in enumerate(top_failures, start=1):
        out_name = f"failure_{rank}_{item['img_path'].stem}.jpg"
        out_path = args.failures_dir / out_name
        save_side_by_side(
            item["img_path"],
            item["gt_boxes"],
            item["pred_boxes"],
            class_names,
            item,
            out_path,
        )
        saved_cases.append(
            {
                "rank": rank,
                "source_image": item["img_path"].name,
                "saved_path": str(out_path).replace("\\", "/"),
                "gt": item["gt_count"],
                "tp": item["tp"],
                "fn": item["fn"],
                "fp": item["fp"],
                "total_errors": item["total_errors"],
            }
        )

    return len(image_files), saved_cases


def write_validation_report(
    report_path, args, weights_hash, val_image_count, metrics, failure_cases
):
    """Write overall metrics, per-class metrics, thresholds, and failure cases to Markdown."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    mp, mr, map50, map50_95 = metrics.box.mean_results()
    per_class_rows = metrics.summary(decimals=4)

    lines = [
        "# Validation Report (VisDrone2019-DET val)",
        "",
        "## Model & Thresholds",
        f"- **Weights path:** `{str(args.weights).replace(chr(92), '/')}`",
        f"- **Weights SHA256:** `{weights_hash}`",
        f"- **Dataset config:** `{str(args.data).replace(chr(92), '/')}`",
        f"- **Validation images:** `{val_image_count}`",
        f"- **Image size (`imgsz`):** `{args.imgsz}`",
        f"- **Validation mAP thresholds:** `conf={args.val_conf}`, `iou={args.val_iou}`",
        f"- **Failure-case matching thresholds:** `conf={args.pred_conf}`, `match_iou={args.match_iou}`",
        "",
        "## Overall Metrics",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Precision (Box-P) | {mp:.4f} |",
        f"| Recall (Box-R) | {mr:.4f} |",
        f"| mAP@50 | {map50:.4f} |",
        f"| mAP@50-95 | {map50_95:.4f} |",
        "",
        "## Per-Class Metrics",
        "| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in per_class_rows:
        lines.append(
            f"| {row['Class']} | {row['Images']} | {row['Instances']} | "
            f"{row['Box-P']:.4f} | {row['Box-R']:.4f} | "
            f"{row['mAP50']:.4f} | {row['mAP50-95']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Failure Cases (Top 5 by FN + FP)",
            "| Rank | Val Image | GT | TP | FN (Missed) | FP (Extra) | Preview | Specific Cause (After Visual Inspection) |",
            "| :---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )

    for case in failure_cases:
        lines.append(
            f"| {case['rank']} | `{case['source_image']}` | {case['gt']} | "
            f"{case['tp']} | {case['fn']} | {case['fp']} | "
            f"`{case['saved_path']}` | *Pending visual inspection* |"
        )

    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    """Run YOLO validation on val, export top failure images, and save report."""
    args = parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(
            f"Weights file not found: '{args.weights}'. Finish training first or pass --weights."
        )

    weights_hash = compute_sha256(args.weights)
    val_images_dir, val_labels_dir, class_names = load_dataset_info(args.data)

    print("=== Evaluation Metadata ===")
    print(f"Weights:    {args.weights}")
    print(f"SHA256:     {weights_hash}")
    print(f"Val thresholds:     conf={args.val_conf}, iou={args.val_iou}, imgsz={args.imgsz}")
    print(f"Failure thresholds: conf={args.pred_conf}, match_iou={args.match_iou}")

    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(args.data),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.val_conf,
        iou=args.val_iou,
        project=str(Path("runs/val").resolve()),
        name="visdrone_eval",
        exist_ok=True,
    )

    val_count, failure_cases = find_failure_cases(
        model, val_images_dir, val_labels_dir, class_names, args
    )

    write_validation_report(
        args.report_out, args, weights_hash, val_count, metrics, failure_cases
    )

    mp, mr, map50, map50_95 = metrics.box.mean_results()
    print("\n=== Validation Results ===")
    print(f"Precision: {mp:.4f} | Recall: {mr:.4f} | mAP50: {map50:.4f} | mAP50-95: {map50_95:.4f}")
    print(f"Report written to: {args.report_out}")
    print(f"Saved {len(failure_cases)} failure images to: {args.failures_dir}")


if __name__ == "__main__":
    main()
