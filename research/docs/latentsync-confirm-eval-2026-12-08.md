# LatentSync LoRA confirmation eval on held-out HDTF clips (2026-12-08)

Result: `lora_lowlr` (LoRA, lr 5e-6) raised LSE-C over the base model on 7 of 8 held-out HDTF clips and all 3 demo clips; `lora_sa_all` helped on the demo clips but not on held-out clips. The first run was cancelled; `lora_sa_all` was re-run in full (`latentsync-confirm-eval2`) and all 99 runs now have scores.

## Setup
- Kaggle T4, `notebooks/kaggle/latentsync_confirm_eval`, 20 DDIM steps, CFG 1.5, seeds 11/12/13, latest TPU sweep 2 checkpoints.
- Clips: 8 HDTF identities that do not appear in the first 4000 sorted clips the TPU sweeps trained on (`selected_clips.json`, all flagged held out), plus demo1-3.
- Paired against base20 on the same clip and seed. Confidence interval: bootstrap over clips (10,000 resamples) of the per-clip mean difference.

## Runs
99 of 99 planned runs scored: base20 33, `lora_lowlr` 33 (first run), `lora_sa_all` 33 (re-run; the first run was cancelled at status CANCEL_ACKNOWLEDGED and I do not know who cancelled it).

## Results: change in LSE-C against base20 (higher is better)
| Method | Clips | Mean change | 95% CI over clips | Clips improved | Mean change in LSE-D |
|---|---|---|---|---|---|
| lora_lowlr, held-out HDTF | 8 | +0.33 | [+0.11, +0.52] | 7 of 8 | -0.08 |
| lora_lowlr, demo | 3 | +0.69 | [+0.65, +0.74] | 3 of 3 | -0.60 |
| lora_sa_all, held-out HDTF | 8 | -0.17 | [-0.58, +0.22] | 3 of 8 | +0.33 |
| lora_sa_all, demo | 3 | +0.49 | [+0.33, +0.77] | 3 of 3 | -0.46 |

Over all 33 paired `lora_lowlr` runs: mean +0.43 LSE-C (sd 0.34), better in 29 of 33.

## Reading
- The `lora_lowlr` gain holds on held-out people but is smaller there (+0.33) than on the demo clips (+0.69). It is a small, consistent improvement in SyncNet confidence, not a large one.
- `lora_sa_all` gained on the demo clips but lost slightly on held-out clips (3 of 8 improved, interval spans zero), so its sweep 2 result does not generalise. The demo clips are the same ones used in the sweep evaluations, so gains there are the more optimistic reading.
- This supports `lora_lowlr` as the best candidate so far.

## Caveats
- LSE-C is a proxy; no human judgement, and image quality was not re-checked.
- 11 clips, all talking-head video of the same kind; HDTF identities are often related (same speakers across sets), so held-out means unseen identity IDs, not unseen speakers in every case.
- No `lora_distill` run in this confirmation (its checkpoint was cut at step 238).

## Files
- results/latentsync/confirm_eval_full.csv
- notebooks/kaggle/latentsync_confirm_eval, latentsync_confirm_eval2
