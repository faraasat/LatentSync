# LatentSync LoRA confirmation eval on held-out HDTF clips (2026-12-08)

Result: `lora_lowlr` (LoRA, lr 5e-6) raised LSE-C over the base model on 7 of 8 held-out HDTF clips and all 3 demo clips; `lora_sa_all` did not hold up on held-out clips. The run was cancelled before it finished, so `lora_sa_all` is incomplete.

## Setup
- Kaggle T4, `notebooks/kaggle/latentsync_confirm_eval`, 20 DDIM steps, CFG 1.5, seeds 11/12/13, latest TPU sweep 2 checkpoints.
- Clips: 8 HDTF identities that do not appear in the first 4000 sorted clips the TPU sweeps trained on (`selected_clips.json`, all flagged held out), plus demo1-3.
- Paired against base20 on the same clip and seed. Confidence interval: bootstrap over clips (10,000 resamples) of the per-clip mean difference.

## Completed runs
82 of 99 planned runs finished with scores: base20 33, `lora_lowlr` 33, `lora_sa_all` 16 (seeds 11 and 12, partly). The job was cancelled (status CANCEL_ACKNOWLEDGED) before the rest ran; I do not know who or what cancelled it.

## Results: change in LSE-C against base20 (higher is better)
| Method | Clips | Mean change | 95% CI over clips | Clips improved |
|---|---|---|---|---|
| lora_lowlr, held-out HDTF | 8 | +0.33 | [+0.11, +0.52] | 7 of 8 |
| lora_lowlr, demo | 3 | +0.69 | [+0.65, +0.74] | 3 of 3 |
| lora_sa_all, held-out HDTF | 8 | -0.08 | [-0.54, +0.31] | 5 of 8 |
| lora_sa_all, demo | 3 | +0.51 | [+0.38, +0.75] | 3 of 3 |

Across all 33 paired `lora_lowlr` runs: mean +0.43 LSE-C (sd 0.34), better in 29 of 33; LSE-D lower by 0.22 on average. Base20 mean LSE-C over the 33 runs is 8.01. The only clip that got worse for `lora_lowlr` was WDA_DanKildee_000 (-0.25); `lora_sa_all` lost 1.05 and 1.17 on it and WDA_JeffMerkley1_000.

## Reading
- The `lora_lowlr` gain holds on held-out people but is smaller there (+0.33) than on the demo clips (+0.69). It is a small, consistent improvement in SyncNet confidence, not a large one.
- `lora_sa_all` gained on the demo clips but not on held-out clips, so its sweep 2 result looks like it does not generalise. Its numbers are partial (16 runs).
- This supports `lora_lowlr` as the best candidate so far.

## Caveats
- LSE-C is a proxy; no human judgement, and image quality was not re-checked.
- 11 clips, all talking-head video of the same kind; HDTF identities are often related (same speakers across sets), so held-out means unseen identity IDs, not unseen speakers in every case.
- `lora_sa_all` incomplete; no `lora_distill` run (its checkpoint was cut at step 238).
- The cancellation means the run was not repeated to full planned size.

## Files
- results/latentsync/confirm_eval_partial.csv
- notebooks/kaggle/latentsync_confirm_eval
