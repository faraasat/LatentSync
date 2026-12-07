# Research notes and experiments on LatentSync 1.6

This branch adds a `research/` folder on top of upstream LatentSync. Upstream code is untouched.

## Contents

| Path | What it is |
|---|---|
| `patches/inference_fp16_on_t4.patch` | One-line fix: `scripts/inference.py` picked fp32 on compute capability 7.5 (T4) and ran out of memory. The patch enables fp16 there. |
| `kaggle/latentsync_nameswap` | Regenerates the mouth for a retimed video on a Kaggle T4, in 4 s segments. |
| `kaggle/latentsync_tpu_sweep`, `latentsync_tpu_sweep2` | Transfer-learning sweeps on a Kaggle TPU (PyTorch/XLA v5e-8): LoRA variants, a zero-initialised mouth head, BitFit-style norm tuning, distillation toward the base model. |
| `kaggle/latentsync_sweep_eval`, `latentsync_sweep2_eval` | GPU evaluation of the sweep checkpoints (SyncNet LSE-C / LSE-D against the base model). |
| `kaggle/latentsync_ft*` | Earlier fine-tune and eval notebooks. |
| `scripts/` | Analysis scripts and the Colab fine-tune script. |
| `results/` | Small CSV summaries of the runs. |
| `docs/` | Write-ups of the main experiments. |

## Findings so far

- Head-only training collapses lip sync. LoRA on late self-attention layers and BitFit hold sync at the baseline level. None of the variants tried so far beats the base model.
- Round 2 results are pending and will be added when the evaluation finishes.

## Notes

- Settings used throughout: DDIM 20 steps, guidance scale 1.5.
- The notebooks are written for Kaggle and expect Kaggle input paths, datasets and kernel sources.
- Pin `mediapipe==0.10.21`; version 0.10.11 is no longer on PyPI.
