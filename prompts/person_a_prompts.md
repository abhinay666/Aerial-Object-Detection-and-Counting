# Part A Prompts (Antigravity / Google Gemini)

Log of prompts used by Person A during data conversion, configuration, training, evaluation, and documentation.

You are helping me build Part A of a take-home hiring task: "Aerial Object Detection and Counting" using the VisDrone2019-DET dataset and Ultralytics YOLO. I am a student, and I must be able to explain EVERY function in a live walkthrough without reading the code. So:
- Write simple, readable Python. No clever one-liners, no unnecessary abstractions.
- Put a short docstring on every function saying what it does and why.
- After each file, give me a plain-English walkthrough of each function, plus 3 questions an interviewer might ask about it.
- Work one step at a time and wait for my confirmation before moving to the next step.

## Project context
My teammate (Person B) is building src/detect_video.py (OpenCV video loop + per-frame CSV counts). I am Person A and own: data conversion, model training, and evaluation. Our work must share the same class names and the same weights file.

## Repo layout (create it)
README.md
requirements.txt
.gitignore            (must ignore data/, weights/, runs/, *.pt)
configs/visdrone.yaml
src/convert_visdrone.py
src/evaluate.py
reports/validation_report.md
reports/failures/
prompts/

Never commit datasets or model weights. Keep them in local folders and document how to fetch them in the README.

## Step 1: src/convert_visdrone.py
Convert VisDrone2019-DET annotations to YOLO format.
- Input annotation line: bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion
- SKIP ignored regions: category 0 (and score 0 in DET annotations). Also drop category 11 ("others").
- Map categories 1-10 to YOLO class ids 0-9: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.
- Convert top-left x, y, w, h to normalized center x, center y, w, h. Read the ACTUAL image width and height for each image (use PIL or cv2); do not assume a size.
- Clamp values to [0, 1] and skip boxes with zero or negative width/height.
- Handle images with no valid boxes by writing an empty label file.
- Use argparse (--src, --dst), and make the script runnable from a clean clone with documented steps. Print a summary at the end: images processed, boxes kept, boxes skipped (by reason).
- Handle the three splits: train (6,471), val (548), test-dev (1,610).
- Add a small sanity-check function that draws converted boxes on a few random images, so I can visually verify the conversion.

## Step 2: configs/visdrone.yaml
Dataset YAML with train/val/test paths and the 10 class names. This is the single source of truth for class names, and the other scripts should read names from here or from the model.

## Step 3: Detector and training
- Fine-tune a pretrained Ultralytics YOLO model on VisDrone. Start with yolov8s or yolo11s (ask me about my GPU and VRAM first and recommend a model size and batch size accordingly; I will tell you my hardware).
- VisDrone has many tiny objects, so use imgsz=960 (or 1280 if VRAM allows) and explain this choice for the README.
- Write a training script or documented command, with settings (model, epochs, imgsz, batch, seed, etc.) saved to a file in the repo (for example reports/training_settings.md).
- Training must be resumable in case it is interrupted.
- Record the final weights path and its SHA256 hash for the README. The same .pt file must be used for the validation report and for Person B's demo video.
- Out of scope: training beyond fine-tuning, tracking, and hardware deployment.

## Step 4: src/evaluate.py
- Run validation on the VisDrone val split (548 images) with the SAME weights used in the demo.
- Report precision, recall and mAP50 (overall and per class), and write them to reports/validation_report.md.
- Print the weights path/hash and the confidence/IoU thresholds used in the report.
- Include a function that finds 5 failure cases: for example, val images with the most missed objects (false negatives) or false positives. Save each as an image with ground truth vs predictions side by side (or overlaid), in reports/failures/.
- For each failure case, help me write a short note naming a SPECIFIC cause (small objects, occlusion, motion blur, crowded scenes, lighting, class confusion like car vs van, and so on). Do not guess: look at the images with me and justify each cause.

## Step 5: Documentation pieces for my part
Draft the README sections for my part: setup steps, dataset fetch instructions, conversion command, training command, evaluation command, and design decisions (imgsz choice, model choice, ignored-region handling). Add a licenses note: VisDrone is for academic/research use and Ultralytics YOLO is AGPL-3.0. Tell me to verify both on their official pages rather than trusting your summary. Also list the AI tools used.

## Ground rules
- Ask me for anything you are unsure of (GPU, OS, dataset location) instead of assuming.
- Do not download datasets without telling me where the license/terms are first.
- Keep dependencies minimal and list them in requirements.txt.
- Start now with Step 1 only, and show me the plan for convert_visdrone.py before writing code.
