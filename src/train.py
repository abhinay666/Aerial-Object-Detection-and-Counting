"""Fine-tune Ultralytics YOLO on VisDrone2019-DET with resumable checkpoints.

Recommended defaults for an 8 GB VRAM / 16 GB RAM laptop GPU (e.g. RTX 5060 Laptop):
    - model: yolo11s.pt (good accuracy/speed tradeoff for small aerial objects)
    - imgsz: 960 (higher resolution than 640 so tiny pedestrians/motors stay visible)
    - batch: 4 (safe peak VRAM/RAM; Ultralytics auto-accumulates gradients to nbs=64)
    - workers: 2 (prevents Windows multiprocessing RAM/pagefile exhaustion)
"""

import argparse
import hashlib
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args():
    """Parse training hyperparameters and checkpoint paths from the command line."""
    parser = argparse.ArgumentParser(
        description="Train or resume YOLO fine-tuning on VisDrone2019-DET."
    )
    parser.add_argument("--data", type=Path, default=Path("configs/visdrone.yaml"))
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="visdrone_yolo11s")
    parser.add_argument(
        "--weights-out",
        type=Path,
        default=Path("weights/visdrone_yolo11s_best.pt"),
        help="Stable path where the final best.pt will be copied for eval and demo.",
    )
    parser.add_argument(
        "--settings-out",
        type=Path,
        default=Path("reports/training_settings.md"),
        help="Markdown file recording training hyperparameters and final weights hash.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted training run from last.pt.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional explicit path to last.pt when using --resume.",
    )
    return parser.parse_args()


def compute_sha256(file_path):
    """Compute the SHA256 hex digest of a file in chunks to verify exact weights."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def get_device_summary():
    """Return a readable GPU/CPU string for logging training hardware."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        return f"cuda:0 ({name}, {vram_gb:.1f} GB VRAM)"
    return "cpu"


def write_training_settings(settings_path, args, weights_path=None, sha256_hash=None):
    """Save training configuration, commands, and final weights hash to Markdown."""
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    weights_str = str(weights_path) if weights_path else "Pending (run training to generate)"
    hash_str = sha256_hash if sha256_hash else "Pending (run training to generate)"

    content = f"""# Training Settings

## Hardware & Rationale
- **Device:** {get_device_summary()}
- **Model choice (`{args.model}`):** YOLO11s balances small-object accuracy and 8 GB VRAM efficiency (~9.4M parameters).
- **Image size (`imgsz={args.imgsz}`):** VisDrone has many tiny pedestrians, bicycles, and motorcycles. Increasing from the default `640` to `960` gives 2.25x more pixels so small targets keep distinct features while `batch={args.batch}` and `workers={args.workers}` stay safely within 8 GB VRAM / 16 GB system RAM.

## Hyperparameters
| Setting | Value |
| :--- | :--- |
| Dataset config (`data`) | `{args.data}` |
| Base weights (`model`) | `{args.model}` |
| Epochs (`epochs`) | `{args.epochs}` |
| Image size (`imgsz`) | `{args.imgsz}` |
| Batch size (`batch`) | `{args.batch}` |
| Early stopping (`patience`) | `{args.patience}` |
| Random seed (`seed`) | `{args.seed}` |
| DataLoader workers (`workers`) | `{args.workers}` |
| Output run dir | `{args.project}/{args.name}` |

## Commands
- **Start training:**
  ```powershell
  python src/train.py --model {args.model} --epochs {args.epochs} --imgsz {args.imgsz} --batch {args.batch} --seed {args.seed}
  ```
- **Resume if interrupted:**
  ```powershell
  python src/train.py --resume
  ```

## Final Weights Artifact
- **Weights path:** `{weights_str}`
- **SHA256:** `{hash_str}`
"""
    settings_path.write_text(content, encoding="utf-8")


def resolve_resume_checkpoint(args):
    """Locate last.pt for resuming an interrupted run, or raise a clear error."""
    if args.checkpoint is not None:
        ckpt_path = args.checkpoint
    else:
        ckpt_path = Path(args.project) / args.name / "weights" / "last.pt"

    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Cannot resume: checkpoint not found at '{ckpt_path}'. "
            "Start a fresh run without --resume first."
        )
    return ckpt_path


def train_model(args):
    """Run fresh YOLO fine-tuning or resume from last.pt, returning the run folder."""
    # Resolve project to an absolute path so Ultralytics does not nest runs/detect/runs/detect.
    project_dir = str(Path(args.project).resolve())

    if args.resume:
        ckpt_path = resolve_resume_checkpoint(args)
        print(f"Resuming training from {ckpt_path}...")
        model = YOLO(str(ckpt_path))
        model.train(resume=True)
    else:
        print(f"Starting fine-tuning with {args.model} on {get_device_summary()}...")
        model = YOLO(args.model)
        model.train(
            data=str(args.data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            workers=args.workers,
            patience=args.patience,
            project=project_dir,
            name=args.name,
            exist_ok=True,
        )

    return Path(model.trainer.save_dir)


def export_best_weights(run_dir, weights_out):
    """Copy best.pt from the run folder to a fixed weights/ path for eval and demo."""
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected best weights at '{best_pt}', but file is missing.")

    weights_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, weights_out)
    return weights_out


def main():
    """Record settings, train or resume YOLO, export best weights, and log SHA256."""
    args = parse_args()
    write_training_settings(args.settings_out, args)

    run_dir = train_model(args)
    final_weights = export_best_weights(run_dir, args.weights_out)
    sha256_hash = compute_sha256(final_weights)

    write_training_settings(
        args.settings_out,
        args,
        weights_path=final_weights,
        sha256_hash=sha256_hash,
    )

    print("\n=== Training Complete ===")
    print(f"Final weights: {final_weights}")
    print(f"SHA256:        {sha256_hash}")
    print(f"Settings log:  {args.settings_out}")


if __name__ == "__main__":
    main()
