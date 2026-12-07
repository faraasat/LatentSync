# LatentSync TPU transfer-learning sweep 2: GPU sync evaluation (2026-12-08)

Result: three LoRA variants raised LSE-C by about 0.5 to 0.6 over the base model on all three clips; longer mouth-head training again broke sync. This is the first positive signal, but it rests on 3 clips and one seed.

## Setup
- Training: Kaggle TPU v5e-8, 4-frame windows (head_long 8), unofficial HDTF-style re-uploads for research use, seed 1234 (`notebooks/kaggle/latentsync_tpu_sweep2`).
- Methods: `lora_lowlr` (LoRA, lr 5e-6, 600 steps), `lora_distill` (LoRA, lr 1e-5, plus MSE to the base model's output; the evaluated checkpoint is step 238, because it hit the 1 h cap), `lora_sa_all` (LoRA on every self-attention layer, lr 1e-5, 600 steps), `head_long` (mouth head only, lr 3e-4, 600 steps).
- Evaluation: Kaggle T4, merged weights, 20 DDIM steps, CFG 1.5, seed 11, demo1-3 (6 s each), SyncNet LSE-C / LSE-D (`notebooks/kaggle/latentsync_sweep2_eval`).

## Results (mean of 3 clips; per-clip values in the CSV)
| Config | LSE-C (higher better) | LSE-D (lower better) | PSNR vs source | teeth detail ratio |
|---|---|---|---|---|
| base20 | 6.10 | 8.22 | 41.8 | 0.92 |
| lora_lowlr | 6.72 | 7.69 | 40.7 | 1.06 |
| lora_distill (step 238) | 6.61 | 7.80 | 41.0 | 1.04 |
| lora_sa_all | 6.62 | 7.68 | 38.7 | 1.09 |
| head_long | 0.75 | 11.27 | 27.5 | 1.07 |

Per-clip LSE-C, base / lowlr / distill / sa_all: demo1 7.43 / 7.90 / 7.89 / 7.70; demo2 5.60 / 6.15 / 6.11 / 6.53; demo3 5.27 / 6.11 / 5.82 / 5.64.

## Reading
- Each of the three LoRA variants scored above the base model on every clip (LSE-C +0.3 to +0.9) and lowered LSE-D by 0.4 to 0.5 on average. The lowest-learning-rate run (`lora_lowlr`) did best by a small margin; the three are within the clip-to-clip spread of each other.
- Round 1's late-layer LoRA and BitFit gave +0.15 and +0.23; these runs give about +0.5 to +0.6. The step count, learning rate and frame count all differ from round 1, so the cause of the gain is not isolated.
- `head_long` repeated round 1's head-only failure (LSE-C 0.36 to 1.05), so longer training of the head alone does not fix it.
- `lora_sa_all` moved the output most (PSNR 38.7 against 41.8), the other two least.
- Distillation did not help on this evidence: `lora_distill` is no better than `lora_lowlr` and was stopped early.

## Caveats
- 3 clips, 1 seed, no variance estimate; LSE-C is a proxy for sync, not a human judgement.
- Training used HDTF-style talking-head clips and the three test clips are LatentSync's own demo clips, so a gain here may not carry to other video.
- Whether the output looks better (teeth, colour, identity) is not measured; the teeth detail ratio of 1.04 to 1.09 against 0.92 is a texture statistic only.
- PSNR is against the source frames, not ground truth for the new audio.

## Next
Re-score the best two on more clips and 3 seeds before claiming an improvement.

## Files
- results/latentsync/tpu_sweep2_gpu_eval_demo1-3.csv
- notebooks/kaggle/latentsync_tpu_sweep2, latentsync_sweep2_eval
