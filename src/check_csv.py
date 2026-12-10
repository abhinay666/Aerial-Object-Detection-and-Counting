"""
check_csv.py -- sanity checks for the counts CSV.

Checks:
  1. CSV has exactly one row per frame of the annotated video.
  2. Frame numbers are 0, 1, 2, ... with no gaps.
  3. For every row, the per-class counts add up to `total`.

Example:
    python src/check_csv.py --video outputs/annotated.mp4 --csv outputs/counts.csv
"""
import argparse
import csv
import sys

import cv2


def count_video_frames(path):
    """Count frames by actually reading them (metadata can be inaccurate)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {path}")
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--csv", required=True)
    args = p.parse_args()

    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("FAILED: CSV has no data rows")

    problems = []
    video_frames = count_video_frames(args.video)
    if len(rows) != video_frames:
        problems.append(f"Row count {len(rows)} != video frames {video_frames}")

    class_cols = [c for c in rows[0].keys() if c not in ("frame", "total")]
    for i, row in enumerate(rows):
        if int(row["frame"]) != i:
            problems.append(f"Row {i}: frame number is {row['frame']}")
        if sum(int(row[c]) for c in class_cols) != int(row["total"]):
            problems.append(f"Row {i}: class counts do not add up to total")

    if problems:
        print("FAILED:")
        for msg in problems[:20]:
            print(" -", msg)
        sys.exit(1)
    print(f"OK: {len(rows)} rows match {video_frames} video frames; all totals consistent.")


if __name__ == "__main__":
    main()
