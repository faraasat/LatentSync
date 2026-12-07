# LatentSync LoRA v2: sync evaluation (2026-12-04)

Result: negative. LoRA v2 lowers lip-sync confidence on every clip tested.

## Setup
- LoRA rank 8 on to_q/k/v/out (audio K/V skipped), zero-init mouth head, mouth-weighted eps loss, 600 steps, 86 clips.
- Run A: lr 2e-5 (Colab T4). Run B: lr 1e-5 (Camber L4). LoRA merged into the UNet; seed 11; 20 DDIM steps, CFG 1.5.
- Metric: SyncNet LSE-C (`sync_conf`, higher is better; `lse_d`, lower is better).
- Clips: LatentSync demo1-3 (single seed, single clip each). No variance estimate.

## sync_conf (LSE-C)
| Clip | base20 | base20 + LoRA B600 | combo + LoRA B600 | base20 + LoRA A600 |
|---|---|---|---|---|
| demo1 | 7.38 | 3.82 | 4.42 | 4.30 |
| demo2 | 5.62 | 1.87 | 2.05 | not run |
| demo3 | 5.35 | 1.13 | 1.30 | not run |

Drop for base20 + LoRA B600: demo1 -48%, demo2 -67%, demo3 -79%. LSE-D rises in every case (8.0 to 10-11 on demo1).
Run A (lr 2e-5) is slightly better than B on demo1 but still far below baseline.

## Caveats
- Rows come from two machines: demo1-2 baseline on Camber (mediapipe 0.10.11), demo2-3 LoRA rows on Colab (mediapipe 0.10.21, onnx 1.16.2, protobuf 4.25; PyPI no longer serves 0.10.11). Same code and seed; no cross-machine check of the baseline was run.
- A600 was evaluated on demo1 only. Intermediate checkpoints (step 100-500) were not evaluated.
- PSNR/LPIPS/white-pixel columns in the CSVs were not analysed.

## Files
- results/latentsync/lora_v2_B600_camber_demo1-2.csv
- results/latentsync/lora_v2_B600_colab_demo2-3.csv
- results/latentsync/lora_v2_A600_colab.csv
- Scripts: notebooks/camber/latentsync_lora_eval/main.py

## Implication for paper P10
LoRA fine-tuning is a reported negative result, not a contribution. The efficiency recipes (fewer steps, W8, crop) stay the paper's core; novelty vs the two IEEE LatentSync PTQ papers is still unchecked.
