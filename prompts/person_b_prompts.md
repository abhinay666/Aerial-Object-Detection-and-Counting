# Part B Prompts (Person B, Sarthak)

## AI tools used

- **Claude (Anthropic)**, via the Claude chat app: planning, scaffolding `src/detect_video.py` and `src/check_csv.py`, merging the two parts of the repo, experiments script, and README drafting.
- **GitHub Copilot**: debugging.

## Combined prompt (summary of my prompts to Claude)

This is one consolidated summary of what I asked Claude over the course of the work, not a word-for-word transcript.

> I am doing the KFT hiring task "Aerial Object Detection and Counting" with a friend. I am Person B (video detection and counting) and my friend is Person A (data conversion, training, evaluation). Help us split the work, and tell me everything I need to do as Person B. Create a project zip I can open directly in VS Code, with `src/detect_video.py` (OpenCV loop that runs a YOLO model on every frame, draws boxes and class labels, writes an annotated video, and writes a per-frame CSV with frame number, count per class, and total) and `src/check_csv.py` (checks the CSV has one row per video frame and the class counts add up to the total).
>
> Help me run it with a pretrained model first, then fix the errors I hit (missing arguments, wrong folder, missing virtual environment and packages, a weights file named `.pt.zip`, the `&` in my folder name breaking commands, git commands run outside the repository). Advise whether my 40 second demo video is too long. Add a `Total: N` overlay to each frame so the count can be seen on the video without checking frames manually.
>
> Then combine my work with my friend's GitHub repository (their converter, training script, evaluation report, failure cases and fine-tuned weights), merge the README, and make it work with their weights (verified by SHA256). List everything that is left to do. Help me test `imgsz` 640/960/1280 and `conf` 0.15/0.25/0.40 on the demo video, using a script so the README numbers are measured rather than guessed, and help me word the README paragraph from the real results. Help me record the demo video's source and license, check the final repository on GitHub, and write this prompt log.

## Notes

- The experiment numbers in the README come from my own run of `src/run_experiments.py`.
- The final demo and `src/check_csv.py` were run on my machine with the shared weights (`weights/visdrone_yolo11s_best.pt`, 960 / 0.25); the check printed `OK: 1014 rows match 1014 video frames; all totals consistent.`
