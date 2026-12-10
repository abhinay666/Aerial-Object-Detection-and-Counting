# Validation Report (VisDrone2019-DET val)

## Model & Thresholds
- **Weights path:** `weights/visdrone_yolo11s_best.pt`
- **Weights SHA256:** `2da17f8c059089fc5d5077cc57a61212e01d85fc338db77e220812a1a3333b91`
- **Dataset config:** `configs/visdrone.yaml`
- **Validation images:** `548`
- **Image size (`imgsz`):** `960`
- **Validation mAP thresholds:** `conf=0.001`, `iou=0.6`
- **Failure-case matching thresholds:** `conf=0.25`, `match_iou=0.5`

## Overall Metrics
| Metric | Value |
| :--- | ---: |
| Precision (Box-P) | 0.5851 |
| Recall (Box-R) | 0.4837 |
| mAP@50 | 0.4870 |
| mAP@50-95 | 0.2931 |

## Per-Class Metrics
| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| pedestrian | 520 | 8844 | 0.6275 | 0.5462 | 0.5642 | 0.2666 |
| people | 482 | 5125 | 0.6566 | 0.4035 | 0.4245 | 0.1669 |
| bicycle | 364 | 1287 | 0.4022 | 0.2720 | 0.2578 | 0.1196 |
| car | 515 | 14064 | 0.7731 | 0.8405 | 0.8481 | 0.5999 |
| van | 421 | 1975 | 0.5825 | 0.5291 | 0.5278 | 0.3798 |
| truck | 266 | 750 | 0.5870 | 0.4640 | 0.4582 | 0.3157 |
| tricycle | 337 | 1045 | 0.4765 | 0.4067 | 0.3845 | 0.2175 |
| awning-tricycle | 220 | 532 | 0.3647 | 0.2293 | 0.1895 | 0.1202 |
| bus | 131 | 251 | 0.7611 | 0.5584 | 0.6326 | 0.4768 |
| motor | 485 | 4886 | 0.6200 | 0.5870 | 0.5830 | 0.2680 |

## Failure Cases (Top 5 by FN + FP)
| Rank | Val Image | GT | TP | FN (Missed) | FP (Extra) | Preview | Specific Cause (After Visual Inspection) |
| :---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | `0000295_02400_d_0000033.jpg` | 317 | 173 | 144 | 103 | `reports/failures/failure_1_0000295_02400_d_0000033.jpg` | **Crowded scene, small objects & class confusion:** Dense lower-right pedestrian/bicycle crowd and distant lane cause 87 missed pedestrians and 22 missed bicycles; 19 `pedestrian` GT boxes were predicted as `people`, plus detections in 13 raw ignored regions count as FP. |
| 2 | `0000295_01800_d_0000030.jpg` | 306 | 145 | 161 | 55 | `reports/failures/failure_2_0000295_01800_d_0000030.jpg` | **Distant tiny objects & occlusion:** Horizon traffic and stacked center-lane cars cause 57 missed pedestrians, 44 missed cars, and 27 missed bicycles; 33 car FPs mostly come from predictions inside distant unannotated ignored-region clusters (13 raw ignored regions). |
| 3 | `0000295_01000_d_0000026.jpg` | 251 | 90 | 161 | 43 | `reports/failures/failure_3_0000295_01000_d_0000026.jpg` | **Small scale at distance & occlusion:** Tiny cars (58 FN) and pedestrians (57 FN) clustered beyond the overhead footbridge and partially tree-occluded vehicles on the far left are missed; extra pedestrian predictions on the right plaza/ignored regions drive FPs. |
| 4 | `0000295_02000_d_0000031.jpg` | 311 | 163 | 148 | 54 | `reports/failures/failure_4_0000295_02000_d_0000031.jpg` | **Crowded sidewalks & ignored regions:** 82 missed pedestrians and 24 missed cars in dense left/right sidewalk crowds and distant top intersection; 30 raw ignored regions cause valid cluster predictions to score as FP, plus `pedestrian`/`people` and `motor`/`bicycle` confusion. |
| 5 | `0000295_02200_d_0000032.jpg` | 193 | 128 | 65 | 128 | `reports/failures/failure_5_0000295_02200_d_0000032.jpg` | **Ignored-region annotation mismatch & fine-grained confusion:** Dense crowds on the left cross-street and right plaza lack GT boxes (11 raw ignored regions), causing 63 pedestrian, 30 car, and 23 bicycle FPs where the model detects real unannotated objects, alongside `motor`→`bicycle` and `van`→`car` confusion. |
