"""Compare imgsz/conf settings on the first N frames and print a markdown table."""
import csv
import subprocess
import sys
import time

WEIGHTS = "weights/visdrone_yolo11s_best.pt"
SOURCE = "data/demo.mp4"
N = 200
RUNS = [(640, 0.25), (960, 0.25), (1280, 0.25), (960, 0.15), (960, 0.40)]

print("| imgsz | conf | avg objects/frame | seconds |", flush=True)
print("|---|---|---|---|", flush=True)
for imgsz, conf in RUNS:
    tag = f"exp_{imgsz}_{conf}"
    out_csv = f"outputs/{tag}.csv"
    start = time.time()
    subprocess.run(
        [sys.executable, "src/detect_video.py",
         "--weights", WEIGHTS, "--source", SOURCE,
         "--output-video", f"outputs/{tag}.mp4", "--output-csv", out_csv,
         "--imgsz", str(imgsz), "--conf", str(conf), "--max-frames", str(N)],
        check=True, stdout=subprocess.DEVNULL)
    secs = time.time() - start
    with open(out_csv) as f:
        rows = list(csv.DictReader(f))
    avg = sum(int(r["total"]) for r in rows) / len(rows)
    print(f"| {imgsz} | {conf} | {avg:.1f} | {secs:.0f} |", flush=True)