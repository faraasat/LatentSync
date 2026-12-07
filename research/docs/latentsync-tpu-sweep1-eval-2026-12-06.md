# LatentSync TPU transfer-learning sweep 1: GPU sync evaluation (2026-12-06)

Result: two of three methods kept lip-sync at the baseline level on 3 clips; the mouth-head-only method destroyed it. Nothing here shows an improvement over the baseline.

## Setup
- Training: Kaggle TPU v5e-8, 400 steps each, 8-frame windows, 4000 HDTF-style clips (unofficial re-uploads, research use), seed 1234 (`notebooks/kaggle/latentsync_tpu_sweep`).
- Methods trained: `head` (zero-init mouth head only, lr 1e-4), `lora_sa_late` (LoRA r4 on late-block self-attention only, lr 1e-5; 36 layers), `bitfit` (norm layers in late blocks plus mouth head, lr 1e-5).
- Not trained: `lora_lowlr` and `lora_distill` ran out of TPU memory (HBM) at 8 frames; rerun queued as `latentsync-tpu-sweep2` at 4 frames.
- Evaluation: Kaggle T4, merged weights, 20 DDIM steps, CFG 1.5, seed 11, LatentSync demo1-3 (6 s each), SyncNet LSE-C/LSE-D (`notebooks/kaggle/latentsync_sweep_eval`).

## Results (mean of 3 clips; per-clip values in the CSV)
| Config | LSE-C (higher better) | LSE-D (lower better) | PSNR vs source | white-pixel excess |
|---|---|---|---|---|
| base20 | 6.10 | 8.22 | 41.8 | 0 |
| head | 0.70 | 11.29 | 27.0 | 0.04-0.05 |
| lora_sa_late | 6.25 | 7.88 | 38.8 | 0 |
| bitfit | 6.33 | 7.86 | 38.8 | 0 |

Per-clip LSE-C, base / lora_sa_late / bitfit: demo1 7.43 / 7.53 / 7.63; demo2 5.60 / 5.99 / 6.00; demo3 5.27 / 5.23 / 5.38.

## Reading
- `head` collapsed LSE-C (0.4-1.0) and produced bright, over-textured teeth (teeth detail ratio 2.9-4.2 vs 0.9-1.0). A head-only, zero-init addition trained on the noise loss does not preserve sync here.
- `lora_sa_late` and `bitfit` sit within about +0.1 to +0.4 LSE-C of the baseline on two clips and -0.04 / +0.11 on demo3. With 3 clips and one seed this is not a measured improvement, and it is not evidence of a loss either.
- Both lowered PSNR against the source from 41.8 to 38.8, so they changed the output somewhat while holding sync. Whether that change is better (sharper teeth, colour) is not measured; teeth detail ratio is 1.3 / 0.85 / 1.3 vs 0.9 for the baseline.

## Caveats
- 3 clips, 1 seed, no variance estimate; small LSE-C differences are inside the clip-to-clip spread.
- Trained on 400 steps only; the earlier v2 LoRA (all attention, 600 steps) dropped LSE-C 48-79%, so the placement and learning rate matter, but this sweep did not isolate which.
- PSNR/LPIPS are against the source frames, not against ground truth for the new audio.

## Files
- results/latentsync/tpu_sweep1_gpu_eval_demo1-3.csv
- notebooks/kaggle/latentsync_tpu_sweep, latentsync_sweep_eval, latentsync_tpu_sweep2
