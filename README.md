# Aerial Object Detection and Counting (VisDrone2019-DET + YOLO11)

Part A of our Aerial Object Detection and Counting pipeline using the **VisDrone2019-DET** dataset and **Ultralytics YOLO11**.

- **Part A (this repository's current implementation):** Dataset conversion (`src/convert_visdrone.py`), canonical class configuration (`configs/visdrone.yaml`), resumable fine-tuning (`src/train.py`), validation & failure analysis (`src/evaluate.py`), and reports (`reports/`).
- **Part B (this repository's current implementation):** OpenCV video detection (`src/detect_video.py`), per-frame CSV object counting, and a CSV consistency checker (`src/check_csv.py`). Part B reads class names from the loaded model, which are the same 10 VisDrone classes defined in `configs/visdrone.yaml`, and uses the same checkpoint as validation (`weights/visdrone_yolo11s_best.pt`).

---

## Repository Layout

```text
├── .gitignore
├── requirements.txt
├── README.md
├── configs/
│   └── visdrone.yaml              # Single source of truth for split paths & 10 class names
├── prompts/                       # Prompts given to AI tools
├── reports/
│   ├── training_settings.md       # Hyperparameters, hardware, commands, final weights SHA256
│   ├── validation_report.md       # Overall & per-class metrics + failure-case table
│   └── failures/                  # Top 5 side-by-side Ground Truth vs Prediction images
├── outputs/                       # Annotated video + counts CSV (not committed)
└── src/
    ├── detect_video.py            # Part B: video detection, boxes, per-frame CSV counts
    ├── check_csv.py               # Part B: verifies CSV rows vs video frames and totals
    ├── convert_visdrone.py        # VisDrone2019-DET -> YOLO converter + visual sanity check
    ├── train.py                   # Resumable YOLO fine-tuning + SHA256 weight export
    └── evaluate.py                # Validation metrics + top-5 failure image generator
```

> **Note:** Datasets (`Datasets/`, `data/`), model weights (`weights/`, `*.pt`), and training logs (`runs/`) are excluded via `.gitignore` and must never be committed.

---

## Setup (From a Clean Clone)

```powershell
git clone https://github.com/abhinay666/Aerial-Object-Detection-and-Counting.git
cd Aerial-Object-Detection-and-Counting

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If running on an NVIDIA GPU on Windows, ensure CUDA-enabled `torch` and `torchvision` are installed (verified on `Python 3.10.11`, `torch 2.11.0+cu128`, `ultralytics 8.4.56`, RTX 5060 Laptop GPU 8 GB VRAM).

---

## Dataset Fetch & Conversion

### 1. Download VisDrone2019-DET
Before downloading, review the dataset terms on the official VisDrone GitHub repository: https://github.com/VisDrone/VisDrone-Dataset.

Download the three splits and place them under `Datasets/` (not committed to git):
- `Datasets/VisDrone2019-DET-train/` (`6,471` images)
- `Datasets/VisDrone2019-DET-val/` (`548` images)
- `Datasets/VisDrone2019-DET-test-dev/` (`1,610` images)

Each split folder should contain `images/` and `annotations/` (`src/convert_visdrone.py` automatically handles both direct and nested unzip layouts).

### 2. Convert Annotations to YOLO Format
```powershell
python src/convert_visdrone.py --src Datasets --dst data/visdrone_yolo
```

- Reads actual image width/height per image with Pillow (no assumed resolution).
- Converts top-left `(x, y, w, h)` to normalized center `(cx, cy, w, h)` clamped to `[0, 1]`.
- Keeps categories `1–10` mapped to YOLO IDs `0–9` (`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`).
- Writes empty `.txt` label files when an image has zero valid boxes, and saves 5 visual sanity-check previews to `reports/sanity_check/`.

Observed conversion totals:
- `train`: `6,471` images, `343,204` boxes kept, `10,346` skipped
- `val`: `548` images, `38,759` boxes kept, `1,410` skipped
- `test-dev`: `1,610` images, `75,102` boxes kept, `2,445` skipped

---

## Training

Fine-tune `yolo11s.pt` on VisDrone:
```powershell
python src/train.py --model yolo11s.pt --epochs 50 --imgsz 960 --batch 4 --seed 42
```

If training is interrupted, resume from the latest epoch checkpoint (`last.pt`):
```powershell
python src/train.py --resume
```

### Shared Weights Artifact (Used for Validation & Person B's Demo)
- **Weights path:** `weights/visdrone_yolo11s_best.pt`
- **SHA256:** `2da17f8c059089fc5d5077cc57a61212e01d85fc338db77e220812a1a3333b91`

Full hyperparameters and hardware details are recorded in [reports/training_settings.md](reports/training_settings.md).

---

## Video Demo and Counting (Part B)

Put the shared weights at `weights/visdrone_yolo11s_best.pt` and a drone video at `data/demo.mp4` (neither is committed).

Verify you have the exact shared weights (hash must match the SHA256 above):
```powershell
python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" weights/visdrone_yolo11s_best.pt
```

Run the demo (same weights, `imgsz=960` as validation):
```powershell
python src/detect_video.py --weights weights/visdrone_yolo11s_best.pt --source data/demo.mp4 --output-video outputs/annotated.mp4 --output-csv outputs/counts.csv --imgsz 960 --conf 0.25
python src/check_csv.py --video outputs/annotated.mp4 --csv outputs/counts.csv
```

Arguments: `--weights`, `--source`, `--output-video`, `--output-csv`, `--conf` (default `0.25`), `--imgsz` (default `960`), `--device` (optional).

### CSV format (`outputs/counts.csv`)
- One row per frame, **0-based** frame number. Frames with no detections are written as all zeros.
- Columns: `frame`, one column per class in class-id order (`pedestrian` ... `motor`), `total`.
- Boxes, labels, the on-screen `Total: N` overlay, and the CSV counts all come from the **same filtered detections list** for each frame, so they cannot disagree.
- `src/check_csv.py` checks that rows equal video frames, frame numbers have no gaps, and class counts sum to `total`.

### Part B design decisions
1. **One detections list per frame:** drawing and counting both read the same list (confidence-filtered), so the video and CSV are consistent by construction.
2. **fps and frame size are read from the input video** so the output video matches the source.
3. **Class names come from the loaded model** (not hard-coded), so the CSV columns always match the weights in use.
4. **`imgsz=960` and `conf=0.25`:** we tested `imgsz` 640/960/1280 and `conf` 0.15/0.25/0.40 on the first 200 frames of the demo video (CPU, single run each). At `conf=0.25`, the average count was 21.6 objects per frame at `imgsz=640` (47 s), 23.9 at 960 (71 s) and 25.2 at 1280 (111 s), so larger input sizes find more objects, but with diminishing returns for a clear cost in time. At `imgsz=960`, `conf=0.15` gave 26.0 objects per frame, `0.25` gave 23.9 and `0.40` gave 20.4, so a lower threshold keeps more detections (including weaker ones). We kept 960 and 0.25 because 960 matches the training resolution and gives a good detail/speed balance, and 0.25 matches the threshold used in the failure-case analysis. These are detection counts, not accuracy measurements, since the demo video has no ground-truth labels, and the timings are rough because each setting was run once.
5. **Per-frame detection only** (no tracking), as the task specifies, so a stationary object is counted again in every frame.

### Demo video
Demo video: "Crossroads Traffic Aerial View - Static Drone" by 
Urban Hush, https://youtu.be/Mp6klx9oeZs. License: Standard YouTube License: Free Stock Video - No Copyright. The video is used locally for demonstration only and is not committed to this repository.
---

## Evaluation & Failure Analysis

Run validation on the `val` split (`548` images) and export the top-5 worst failure cases (`reports/failures/`):
```powershell
python src/evaluate.py --weights weights/visdrone_yolo11s_best.pt --data configs/visdrone.yaml
```

### Validation Summary (`imgsz=960`, `conf=0.001`, `iou=0.60`)
- **Precision:** `0.5851`
- **Recall:** `0.4837`
- **mAP@50:** `0.4870`
- **mAP@50-95:** `0.2931`

See [reports/validation_report.md](reports/validation_report.md) for the full 10-class table and visually verified causes for all 5 failure cases in `reports/failures/`.

---

## Design Decisions

1. **Image resolution (`imgsz=960`):** VisDrone aerial frames contain dense clusters of tiny objects (`pedestrian`, `bicycle`, `motor`). Training at `960` gives 2.25× more pixels than `640` so small objects preserve discriminative features, while still fitting cleanly within 8 GB VRAM (unlike `1280`, which forces tiny batches and slows training).
2. **Model & memory settings (`yolo11s.pt`, `batch=4`, `workers=2`):** YOLO11s (`~9.4M` parameters, `21.3` GFLOPs) balances small-object accuracy with fast inference on a laptop RTX 5060 (8 GB VRAM). Using `batch=4` and `workers=2` prevents Windows multiprocessing RAM exhaustion on a 15.5 GB RAM machine while Ultralytics automatically accumulates gradients to nominal batch size `64`.
3. **Ignored-region handling (`category=0`, `score=0`, `category=11`):** VisDrone `category=0` marks dense or ambiguous ignored regions, `score=0` marks ignored DET boxes, and `category=11` is `"others"`. Dropping them produces clean 10-class training labels (`0–9`), with the documented trade-off (visible in `reports/failures/`) that valid predictions inside unannotated ignored clusters count as false positives during standard YOLO evaluation.

---

## Licenses (Verify Official Sources)

- **VisDrone2019-DET Dataset:** Distributed for **academic and research use** (non-commercial).
- **Ultralytics YOLO:** Released under **AGPL-3.0** (commercial use without open-sourcing requires a separate Ultralytics commercial license).

> **Important:** Please verify the exact, current license terms directly on the official [VisDrone Dataset repository](https://github.com/VisDrone/VisDrone-Dataset) and [Ultralytics repository](https://github.com/ultralytics/ultralytics) rather than relying on this summary.

---

## AI Tools Used

- **Antigravity AI Coding Assistant (Google Gemini) (Part A):** Used to help structure Python modules, debug Windows path/memory issues during training, extract validation metrics, inspect failure-case images, and draft documentation.
- **Claude (Anthropic) (Part B):** Used to scaffold `src/detect_video.py` and `src/check_csv.py`, plan the CSV format, and help merge the two parts.
- **GitHub Copilot (Part B):** Used for debugging.

Prompts are saved in `prompts/`.
