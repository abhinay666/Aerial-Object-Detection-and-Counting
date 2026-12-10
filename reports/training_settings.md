# Training Settings

## Hardware & Rationale
- **Device:** cuda:0 (NVIDIA GeForce RTX 5060 Laptop GPU, 7.9 GB VRAM)
- **Model choice (`yolo11s.pt`):** YOLO11s balances small-object accuracy and 8 GB VRAM efficiency (~9.4M parameters).
- **Image size (`imgsz=960`):** VisDrone has many tiny pedestrians, bicycles, and motorcycles. Increasing from the default `640` to `960` gives 2.25x more pixels so small targets keep distinct features while `batch=4` and `workers=2` stay safely within 8 GB VRAM / 16 GB system RAM.

## Hyperparameters
| Setting | Value |
| :--- | :--- |
| Dataset config (`data`) | `configs\visdrone.yaml` |
| Base weights (`model`) | `yolo11s.pt` |
| Epochs (`epochs`) | `50` |
| Image size (`imgsz`) | `960` |
| Batch size (`batch`) | `4` |
| Early stopping (`patience`) | `15` |
| Random seed (`seed`) | `42` |
| DataLoader workers (`workers`) | `2` |
| Output run dir | `runs/detect/visdrone_yolo11s` |

## Commands
- **Start training:**
  ```powershell
  python src/train.py --model yolo11s.pt --epochs 50 --imgsz 960 --batch 4 --seed 42
  ```
- **Resume if interrupted:**
  ```powershell
  python src/train.py --resume
  ```

## Final Weights Artifact
- **Weights path:** `weights\visdrone_yolo11s_best.pt`
- **SHA256:** `2da17f8c059089fc5d5077cc57a61212e01d85fc338db77e220812a1a3333b91`
