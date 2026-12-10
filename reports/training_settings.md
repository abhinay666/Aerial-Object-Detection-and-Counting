# Training Settings

## Hardware & Rationale
- **Device:** cuda:0 (NVIDIA GeForce RTX 5060 Laptop GPU, 7.9 GB VRAM)
- **Model choice (`yolo11s.pt`):** YOLO11s balances small-object accuracy and 8 GB VRAM efficiency (~9.4M parameters).
- **Image size (`imgsz=960`):** VisDrone has many tiny pedestrians, bicycles, and motorcycles. Increasing from the default `640` to `960` gives 2.25x more pixels so small targets keep distinct features while still fitting `batch=8` in 8 GB VRAM.

## Hyperparameters
| Setting | Value |
| :--- | :--- |
| Dataset config (`data`) | `configs/visdrone.yaml` |
| Base weights (`model`) | `yolo11s.pt` |
| Epochs (`epochs`) | `50` |
| Image size (`imgsz`) | `960` |
| Batch size (`batch`) | `8` |
| Early stopping (`patience`) | `15` |
| Random seed (`seed`) | `42` |
| DataLoader workers (`workers`) | `4` |
| Output run dir | `runs/detect/visdrone_yolo11s` |

## Commands
- **Start training:**
  ```powershell
  python src/train.py --model yolo11s.pt --epochs 50 --imgsz 960 --batch 8 --seed 42
  ```
- **Resume if interrupted:**
  ```powershell
  python src/train.py --resume
  ```

## Final Weights Artifact
- **Weights path:** `Pending (run training to generate)`
- **SHA256:** `Pending (run training to generate)`
