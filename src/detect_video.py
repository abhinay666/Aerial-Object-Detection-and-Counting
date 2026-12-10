"""
detect_video.py  --  Sarthak's main script.

Reads a drone video, runs a YOLO detector on every frame, draws boxes and
class labels, writes an annotated video, and writes a per-frame counts CSV.

KEY DESIGN RULE: each frame produces ONE filtered list of detections.
The boxes we draw and the counts we write both come from that same list,
so the video and the CSV can never disagree.

Example:
    python src/detect_video.py \
        --weights weights/visdrone_yolo11s_best.pt \
        --source data/demo.mp4 \
        --output-video outputs/annotated.mp4 \
        --output-csv outputs/counts.csv
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Detect and count objects in a drone video.")
    p.add_argument("--weights", required=True, help="Path to .pt weights file")
    p.add_argument("--source", required=True, help="Input video path")
    p.add_argument("--output-video", default="outputs/annotated.mp4")
    p.add_argument("--output-csv", default="outputs/counts.csv")
    p.add_argument("--conf", type=float, default=0.25,
                   help="Confidence threshold: detections below this are dropped")
    p.add_argument("--imgsz", type=int, default=960,
                   help="Inference image size. Larger helps with tiny drone objects")
    p.add_argument("--device", default=None, help="e.g. 'cpu', '0'. Default: auto")
    p.add_argument("--max-frames", type=int, default=None,
               help="Stop after this many frames (for quick tests)")
    return p.parse_args()


def get_class_names(model):
    """Return class names as a list ordered by class id (id 0, 1, 2, ...)."""
    # model.names is a dict {id: name}; sort by id to get a fixed column order.
    return [model.names[i] for i in sorted(model.names)]


def run_detection(model, frame, conf, imgsz, device):
    """Run the model on one frame and return a filtered list of detections.

    Each detection is a dict: {"cls": int, "conf": float, "box": (x1, y1, x2, y2)}.
    """
    result = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append({
            "cls": int(box.cls[0]),
            "conf": float(box.conf[0]),
            "box": (int(x1), int(y1), int(x2), int(y2)),
        })
    return detections


def color_for_class(cls_id):
    """Deterministic BGR colour per class so the same class is always the same colour."""
    palette = [
        (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),
        (49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
        (52, 147, 26), (187, 212, 0),
    ]
    return palette[cls_id % len(palette)]


def draw_detections(frame, detections, class_names):
    """Draw a box and a 'name conf' label for every detection (in place)."""
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        color = color_for_class(det["cls"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{class_names[det['cls']]} {det['conf']:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        top = max(y1 - th - baseline, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw, top + th + baseline), color, -1)
        cv2.putText(frame, label, (x1, top + th), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    # Overlay the total count in the top-left corner.
    # len(detections) is exactly the 'total' written to the CSV for this frame.
    text = f"Total: {len(detections)}"
    cv2.rectangle(frame, (10, 10), (190, 50), (0, 0, 0), -1)
    cv2.putText(frame, text, (18, 38), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 255), 2, cv2.LINE_AA)

def count_detections(detections, num_classes):
    """Return (per_class_counts list, total) from the SAME detections we drew."""
    counter = Counter(d["cls"] for d in detections)
    per_class = [counter.get(i, 0) for i in range(num_classes)]
    return per_class, sum(per_class)


def main():
    args = parse_args()

    model = YOLO(args.weights)
    class_names = get_class_names(model)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.source}")

    # Read fps and size from the input so the output matches it exactly.
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path(args.output_video).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(args.output_video, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    frame_idx = 0  # 0-based frame numbering (document this in the README)
    with open(args.output_csv, "w", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["frame"] + class_names + ["total"])

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break
            detections = run_detection(model, frame, args.conf, args.imgsz, args.device)
            draw_detections(frame, detections, class_names)
            per_class, total = count_detections(detections, len(class_names))

            writer.write(frame)
            csv_writer.writerow([frame_idx] + per_class + [total])

            if frame_idx % 20 == 0:
                print(f"frame {frame_idx}: {total} objects")
            frame_idx += 1

    cap.release()
    writer.release()
    print(f"Done. {frame_idx} frames.")
    print(f"Video: {args.output_video}")
    print(f"CSV:   {args.output_csv}")


if __name__ == "__main__":
    main()
