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

- Head-only training collapses lip sync, including with longer training (LSE-C 0.4 to 1.0 against 6.10 for the base model).
- Round 1: LoRA on late self-attention layers and BitFit hold sync at the baseline level (LSE-C 6.25 and 6.33).
- Round 2: three LoRA variants scored above the base model on all three demo clips (mean LSE-C 6.6 to 6.7 against 6.10; LSE-D 7.7 to 7.8 against 8.22). This is 3 clips and one seed, so it is a lead and not a confirmed improvement. See `docs/latentsync-tpu-sweep2-eval-2026-12-08.md`.
- Confirmation run (8 held-out HDTF clips plus 3 demo clips, 3 seeds, 99 runs): the lowest-learning-rate LoRA raised LSE-C on 7 of 8 held-out clips (mean +0.33, 95% interval +0.11 to +0.52) and all demo clips; the all-self-attention LoRA gained on the demo clips but not on held-out clips (mean -0.17, interval -0.58 to +0.22). See `docs/latentsync-confirm-eval-2026-12-08.md`.

## Notes

- Settings used throughout: DDIM 20 steps, guidance scale 1.5.
- The notebooks are written for Kaggle and expect Kaggle input paths, datasets and kernel sources.
- Pin `mediapipe==0.10.21`; version 0.10.11 is no longer on PyPI.
