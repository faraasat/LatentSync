# LatentSync: shrink / quantize / improve (digest, 2026-11-21)
Status: desk research + untested bench plan. No GPU run yet. Sources fetched 2026-11-21 (README, stage2_512.yaml, inference.py; arXiv abstracts via search). Not full-text read.

## Baseline facts (repo, Apache-2.0, v1.6 = 2025-06-11, 512px)
- SD1.5-style 3D UNet (AnimateDiff motion modules), ch [320,640,1280,1280], in 13/out 4, 16 frames, VAE sd-vae-ft-mse, Whisper-tiny audio via cross-attn, DDIM 20 steps default, CFG 1.0-3.0.
- Training losses: recon + LPIPS + TREPA(10) + SyncNet(0.05), pixel space via one-step x0 estimate.
- Inference VRAM: 8 GB (v1.5), 18 GB (v1.6). fp16 only; `--enable_deepcache` exists (interval 3). No int8/ONNX/TRT.
- Param count not stated in repo (SD1.5 UNet ~860M + motion modules: expect ~1.0-1.1B; verify by counting).

## Related work found (abstract level only)
- Lip Forcing 2606.11180: distills 50-step teacher (OmniAvatar finetune, not LatentSync) to 2 steps; reports 1 step keeps timing, loses fine articulation/sync; ~4.7x faster than LatentSync (their number).
- HighSync 2605.16918: SD1.5 + 12-frame temporal module, drops SyncNet supervision, 512px.
- EditYourself 2601.22127: FP8 base weights, BF16 LoRA/final proj, ~2.5x (DiT, not LatentSync).
- EfficientSync 2608.18832 / FlashLips 2512.20033: non-diffusion, 100-166 FPS, lower sync than LatentSync.
- No paper found that quantizes or distills LatentSync itself (search-level; not exhaustive).

## Levers, ranked by expected payoff / effort
| # | Lever | Expect | Risk |
|---|---|---|---|
| 1 | Fewer steps (20->10->5) + DeepCache interval sweep + CFG 1.0 vs 1.5 | 2-4x latency, cheap | sync/identity drop; map the Pareto |
| 2 | Weight-only INT8/FP8 on UNet (torchao / optimum-quanto), keep VAE + SyncNet fp16, keep temporal/attn out-proj fp16 | ~2x weight memory; may make v1.6 fit 16 GB | mouth-region detail; Q-Diffusion/ViDiT-Q show timestep-dependent act. ranges, so W8A16 first, W8A8 later |
| 3 | torch.compile + SDPA/flash-attn + channels_last, VAE tiling/batching | 1.3-2x | none to quality |
| 4 | Mask-region-only compute: UNet already sees masked lower face; crop to face box (256 vs 512) for most frames | big | seams |
| 5 | Step distillation (LCM/ADD/DMD-style) with SyncNet+TREPA as reward, student init from LatentSync | 5-10x | needs training (A100-class; not free Kaggle); Lip Forcing says 2 steps, not 1 |
| 6 | Prune/width-shrink UNet + distill (SnapFusion/BK-SDM style); drop mid-block attn | 30-50% | needs retrain |
| 7 | Quality: temporal consistency (frame overlap/blending across 16-frame windows), color match of mouth region to source, 512px for v1.5 teeth detail, SyncNet-guided sampling | quality | eval needed |

## Eval protocol (all levers)
Fixed 20-clip set (HDTF/VoxCeleb2 test or own clips, record ids), same seed. Metrics: LSE-C/LSE-D (repo SyncNet eval), FID/FVD or LPIPS vs source on non-mouth region (identity drift), temporal flicker (mean frame diff in mouth region), latency/clip, peak VRAM. Report paired deltas vs fp16 20-step, CI by bootstrap over clips. Pre-register thresholds before runs (repo lesson: dry-run gates first).

## Novelty/venue note
Likeliest publishable angle: systematic quantization + step/cache Pareto for SyncNet-supervised lip-sync diffusion (none found), plus a "v1.6 on 16 GB" result. Needs full-text prior-art check before any claim. Bar per memory: modest systematic study is acceptable (QMI precedent).

## Dry run result (Kaggle T4, kernel farasatali/latentsync-dryrun v3, 2026-11-22; results/latentsync/dryrun_v3_summary.csv)
Setup: v1.6 UNet, fp16 forced, py3.10 uv venv, 3 repo demo clips, one seed (1247), SyncNet conf from repo eval. n=3, descriptive only. Clip lengths differ, so compare configs within a clip.
- v1.6 UNet = 1267M params. Peak allocated VRAM 11.0-11.4 GB in fp16 (README says 18 GB minimum; allocated peak is lower, reserved was higher, DeepCache run OOM'd at 16 GB T4).
- Baseline (20 steps, cfg 1.5) sync conf 8.42 / 6.31 / 7.18; 1291 / 2651 / 2465 s per clip on T4.
- 10 steps: 8.40 / 6.12 / 7.09; 743 / 1531 / 1433 s (~0.57x time, sync within 0.2).
- cfg 1.0 (20 steps): 6.42 / 3.87 / 5.53; 757 / 1549 / 1451 s (~0.58x time, sync -2.0 to -2.4). CFG 1.5 doubles UNet passes for a large sync gain.
- DeepCache interval 3: OOM on all 3 clips (T4 16 GB), so no result.
Gate: harness reproduces and runs; no reference LSE-C from the repo to compare, so "reproduces README quality" is NOT verified. Next: 10-step + cfg sweep (5, 8, 10, 15 steps; cfg 1.2-2), int8 weight-only, DeepCache with expandable_segments, more clips and seeds, a reference-sync baseline on real video.

## Sweep v1 (Kaggle T4, kernel farasatali/latentsync-sweep, 2026-11-22; results/latentsync/sweep_v1_summary.csv)
3 demo clips trimmed to 6 s, one seed, fp16, v1.6. n=3 from 3 source videos: descriptive only, no CIs. Time = whole pipeline incl. fixed overhead (face detect, VAE), so step savings are understated.
| Config | Sync conf (c1/c2/c3) | Time s | Peak GB |
|---|---|---|---|
| 20 steps cfg1.5 (base) | 7.94/5.81/6.02 | 687 | 10.87 |
| 15 steps | 7.96/5.85/6.07 | 543 | 10.87 |
| 10 steps | 7.87/5.79/6.00 | 401 | 10.87 |
| 5 steps | 7.76/5.61/6.13 | 258 | 10.87 |
| 10 steps cfg1.2 | 6.85/4.40/5.32 | 401 | 10.87 |
| 10 steps cfg2.0 | 8.68/7.12/6.62 | 400 | 10.87 |
| 10 steps + DeepCache3 | 7.82/5.60/6.17 | 257 | 12.92 |
| 10 steps simulated int8 weights | 7.84/5.73/6.04 | 400 | 10.87 |
| 10 steps torchao int8wo | 7.08/4.75/3.48 | 437 | 10.25 |
Read: (1) steps 20->5 costs <=0.3 sync here; 10 steps + DeepCache is ~2.7x faster than baseline with sync within 0.2. (2) Guidance is the strongest sync lever: cfg2.0 beats 1.5 by +0.7 to +1.3 at no time cost (cfg>1 still costs 2 passes); visual cost of high cfg (jitter/distortion per README) NOT measured. (3) Simulated int8 weights lose nothing, but real torchao int8wo loses 0.8-2.5 sync and is slower; the two disagree, so the torchao result is likely an implementation/numerics issue (fp16 path), not evidence that int8 hurts. Needs a debug before any claim. (4) Peak memory barely moves (10.87 -> 10.25 GB), activations dominate; DeepCache adds 2 GB.
Caveats: sync conf only (no identity/FID/flicker/visual check), no reference score, PYTORCH expandable_segments fixed the DeepCache OOM.
Next: debug int8 (per-layer sensitivity, W8A16 via custom Linear), add visual metrics + more clips/seeds, cfg 2-3 visual check, torch.compile, then a distillation plan.

## INT8 debug + visual metrics + seeds (Kaggle T4, kernel farasatali/latentsync-int8-quality, 2026-11-23; results/latentsync/int8_quality_v1_summary.csv)
42 runs (14 configs x 3 clips, 6 s, fp16, v1.6), all ok, 22.2k s total. n=3 clips, descriptive. ref = the 20-step cfg1.5 output of the same clip (seed 1247); src = source video.
| Config | Sync c1/c2/c3 | PSNR vs ref dB | LPIPS vs ref | Peak GB |
|---|---|---|---|---|
| base_s20 | 7.94/5.81/6.02 | - | - | 10.87 |
| s10 | 7.87/5.79/6.00 | 45.6/47.8/46.2 | .009/.006/.010 | 10.87 |
| s5 | 7.76/5.61/6.13 | 45.7/45.8/46.0 | .008/.006/.011 | 10.87 |
| s10 + DeepCache3 | 7.82/5.60/6.17 | 45.5/47.4/46.0 | .009/.006/.011 | 12.92 |
| s10 cfg2.0 | 8.68/7.12/6.62 | 44.9/47.4/46.2 | .010/.006/.010 | 10.87 |
| s10 real W8A16 Linear (own impl) | 7.84/5.71/6.07 | 45.1/47.8/46.3 | .010/.006/.010 | 10.24 |
| s10 sim int8 Linear / Conv / motion | 7.89/5.66/6.11; 7.89/5.72/6.12; 7.82/5.80/6.10 | ~45-48 | <=.011 | 10.87 |
| s10 sim int4 per-channel Linear | 7.97/6.16/6.25 | 45.0/47.4/46.1 | .010/.006/.011 | 10.87 |
| s10 seeds 2, 3 (no change) | 7.59/5.88/6.02; 8.11/6.59/6.36 | 44.8-47.0 | <=.010 | 10.87 |
| s5 seeds 2, 3 | 7.49/5.88/6.13; 8.11/6.77/6.39 | 45.4-46.8 | <=.008 | 10.87 |
Read:
1. Own real int8 weight-only Linear matches fp16 sync (within 0.1) and saves 0.63 GB; so the earlier torchao 0.7 int8wo drop (7.08/4.75/3.48) is a torchao-path problem on this model/GPU, not an int8 limit. Cause not diagnosed.
2. Seed-to-seed sync spread (up to ~0.8 on a clip) is larger than the differences among 5-20 steps, int8, int4-sim, and DeepCache. At this n these are indistinguishable by sync; and drift from the 20-step output (PSNR ~45-48 dB, LPIPS <=0.011) is the same size for a seed change as for any compression config, so compression adds no measurable drift beyond seed noise on this metric. Only cfg2.0 (+0.7 to +1.3) clearly exceeds seed spread.
3. 4-bit per-channel sim on Linear layers is not worse on sync/drift (needs visual check, group-wise, activations, and real kernels; memory would shrink only for Linear weights).
4. Mouth-region sharpness (Laplacian variance, out/src) is ~0.55-0.60 on clips 1-2 for every config incl. baseline (clip 3 = 1.0, bbox may be degenerate): generated mouth is about half as sharp as the source. Consistent with the known v1.6 softness; this is a quality-improvement target independent of compression. Flicker ratio ~0.9-1.07 (no flicker excess).
Caveats: bbox for sharpness/flicker derived from baseline diff vs source; PSNR/LPIPS vs ref are fidelity-to-baseline, not quality; no human/visual review; no activation quantization; no real int4 kernels; latency numbers vary run to run (base 687 s vs 843 s), compare within a run.

## Fast/small recipe + mouth sharpening (Kaggle T4, kernels farasatali/latentsync-fast and latentsync-sharpen, 2026-11-24; results/latentsync/fast_v1_summary.csv, sharpen_v1_summary.csv)
Same 3 clips, 6 s, v1.6 fp16, n=3, descriptive. **Metric validity fix:** demo3 is 30 fps (demo1, demo2 are 25 fps) and the pipeline writes 25 fps, so frame-index comparisons against the source are misaligned on demo3. Sharpness ratio, flicker ratio, psnr_src, lpips_src, and the mouth bbox are INVALID for demo3 in all kernels so far (bbox covered the whole frame; the 'sharp 1.0' for demo3 is an artifact). Sync conf and the vs-baseline (ref) metrics stay valid. The unsharp results on demo3 below were applied to the whole frame and are not meaningful.
Fast kernel (33 of 36 runs ok; r1_compile failed in torch.dynamo, error not diagnosed):
| Config | Sync c1/c2/c3 | Time s | Size MB | Peak GB |
|---|---|---|---|---|
| base 20 steps cfg1.5 | 7.94/5.81/6.02 | 762 | 2418 | 10.87 |
| 10 steps | 7.87/5.79/6.00 | 441 | 2418 | 10.87 |
| R1: 6 steps, cfg2.0 first 50% of steps, then audio-branch only | 7.25/4.81/5.81 | 264 | 2418 | 10.87 |
| R1 8 steps | 7.20/4.85/5.74 | 313 | 2418 | 10.87 |
| R1 seeds 2, 3 | 6.90/5.13/5.58; 7.63/5.87/6.33 | 265 | 2418 | 10.87 |
| R1 + real int8 all weights | 7.26/4.81/5.80 | 273 | 1212 | 9.69 |
| R1 + real int4 g128 | 7.73/6.58/6.29 | 277 | 628 | 9.12 |
| R1 + real int4 g64 | 7.51/6.14/6.43 | 277 | 645 | 9.14 |
| 10 steps + int8 all | 7.85/5.73/6.13 | 444 | 1212 | 9.69 |
| 10 steps + int4 g128 | 8.46/7.27/6.58 | 448 | 628 | 9.12 |
Read:
1. CFG truncation (R1) is NOT a win: it loses ~0.5-1.0 sync vs 10 steps and is no better than the earlier 5-step full-CFG run (7.76/5.61/6.13 at ~258 s in a faster run) at similar cost. Dropped.
2. Real int8 on all Linear+Conv weights: size -50% (2418 -> 1212 MB), peak VRAM -1.2 GB, sync unchanged, time +1-3%. Safe default.
3. Real int4 (g128): size -74% (628 MB), peak -1.75 GB, +3% time. Sync rose in all 3 clips at both step settings (+0.5 to +1.5), while PSNR vs baseline fell (43-45 dB vs 45-48 for others). Unexplained; plausible that quantization noise exaggerates mouth motion, which SyncNet confidence rewards. NOT shown to be a quality gain: needs visual/LSE-D/identity review before use.
4. Time at 20 steps: UNet 632 of 762 s (83%), VAE decode 49 s, face affine 9 s, paste-back 5 s. At 6 steps: UNet 145 of 264 s (55%), decode 50 s, other ~70 s. Further speedups must now target VAE decode and fixed overhead, not the UNet.
Sharpen kernel (valid on demo1, demo2 only): unsharp mask s1.2 on a feathered mouth bbox raises Laplacian-variance ratio 0.54-0.58 -> 1.24-1.32 (a0.8) and 2.1-2.2 (a1.5); sync within +-0.2; flicker ratio +0.06 to +0.1. Visual check of demo1 strip: baseline teeth are smeared versus the source's sharp teeth, and unsharp only enhances edges; it does not restore tooth detail. The sharpness metric is easy to game and overstates the gain. GFPGAN failed on all clips (torchvision functional_tensor import; the sed patch did not apply). Restoring real detail likely needs a restoration model or fine-tune (HighSync-style 512px), not post-sharpening.
Next: fix metrics (resample source to 25 fps), retry GFPGAN/CodeFormer with a working patch, int4 visual+LSE-D check, capture the compile error, try VAE-decode speedups.

## Follow-up v1 (T4, 3 clips x 6 s @25 fps, seed 1247; fps bug fixed, all metrics valid; descriptive, n=3)
Means over clips. Kernel farasatali/latentsync-followup; data in results/latentsync/followup_v1_*.csv, strips/cmp_*.png (src|s20|s10|w8|w4g128|vaecl|taesd).

| config | sec | UNet s | decode s | size MB | sync | LSE-D | sharp | PSNR vs s20 |
|---|---|---|---|---|---|---|---|---|
| s20 fp16 | 839 | 707 | 54 | 2418 | 6.64 | 7.82 | 0.59 | - |
| s10 fp16 | 487 | 358 | 54 | 2418 | 6.59 | 7.81 | 0.58 | 46.6 |
| s10 W8 | 490 | 362 | 54 | 1212 | 6.59 | 7.83 | 0.58 | 46.5 |
| s10 W4 g128 | 494 | 366 | 54 | 628 | 7.43 | 7.28 | 0.65 | 44.3 |
| s10 W4 g64 | 495 | 366 | 54 | 645 | 7.31 | 7.33 | 0.62 | 45.7 |
| s6 fp16 | 345 | 216 | 54 | 2418 | 6.53 | 7.89 | 0.58 | 46.2 |
| s6 W8 + channels_last VAE | 452 | 242 | 96 | 1212 | 6.48 | 7.88 | 0.58 | 46.2 |
| s6 W8 + TAESD | 296 | 217 | 3 | 1212 | 6.70 | 7.71 | 0.62 | 45.6 |

- W4 gain in sync and LSE-D is consistent across metrics, but strips show slightly more saturated lips/colour shift. Treat as an artefact until a human review; not a proven quality gain. Weight quantization gives no speedup (dequantize each call); the benefit is size and VRAM only.
- channels_last VAE is slower (decode 54 -> 96 s): drop. TAESD decode 54 -> 3 s (saves ~50 s, ~15% of s6), sync preserved, but output is softer and pinker in strips; optional "draft" mode.
- Post-processing on mouth bbox (s10 and s10 W4, n=6): base sharp 0.67; unsharp 0.4 -> 0.99, sync unchanged; unsharp 0.8 -> 1.53 (over-sharpens); GFPGAN w1.0 -> 2.16, sync -0.35, flicker 1.10 (over-restored, risk); GFPGAN w0.5 -> 0.99, sync -0.3. Sharpness ratio is a Laplacian-variance proxy only; teeth detail still not recovered visually.
- torch.compile: mode 1 fails in dynamo (AssertionError in collect_parameters, UnspecializedNNModuleVariable, torch 2.5.1; caused by the module wrappers/hooks); mode 2 (suppress_errors) falls back to eager, no speedup observed. Not pursued.
- Best practical config tested: 10 steps, cfg 1.5-2.0, W8 (1.2 GB), mild unsharp 0.4 -> ~1.7x faster than default, half the size, sync equal, sharpness near source.

## Validation v1 (T4, 3 clips x 3 new seeds 2024/7/99 = 9 paired runs per config; kernel farasatali/latentsync-validate)
| config | sec | size MB | sync | LSE-D | sharp | PSNR vs s20 | mouth dL | da | db | sat ratio vs s20 |
|---|---|---|---|---|---|---|---|---|---|---|
| s20 fp16 | 816 | 2418 | 6.48 | 7.94 | 0.62 | - | 0 | 0 | 0 | 1.00 |
| s10 W8 | 470 | 1212 | 6.39 | 8.00 | 0.61 | 46.6 | -0.10 | 0.05 | 0.10 | 1.00 |
| s10 W4 g128 | 475 | 628 | 7.34 | 7.39 | 0.71 | 43.9 | +5.5 | +0.87 | +2.84 | 1.07 |
- W8: sync diff vs 20-step -0.09 (range -0.23..+0.03, 9 pairs), no colour shift: 1.7x faster, half size, effectively lossless. Holds across seeds.
- W4 g128: sync higher in 9/9 pairs (+0.86), but mouth region is brighter (+5.5 L) and more saturated (+7%, yellow/red shift). So the sync/sharpness gain is confounded with a systematic brightness/colour shift; not a quality gain. Needs calibration-based quantization (AWQ/GPTQ-style) or a colour-corrected W4 before it can be claimed.
- Methods so far are inference-level only (steps, PTQ, post-filters); no new layers, fine-tuning or distillation.

## Frontier v1 (colour control; 3 clips, seed 1247, 10 steps; kernel farasatali/latentsync-frontier)
Hypothesis under test: INT4's sync gain is an artefact of its mouth brightness/saturation shift.
| variant (mouth bbox, feathered) | sync | LSE-D |
|---|---|---|
| b10 (fp16 10 steps) | 6.59 | 7.81 |
| b10 + L+3 / L+6 | 6.29 / 6.18 | 8.07 / 8.26 |
| b10 + sat x1.07 / x1.15 | 6.50 / 6.46 | 7.86 / 7.88 |
| b10 + INT4-like shift (L+5.5, a+0.87, b+2.84) | 6.19 | 8.21 |
| INT4 g128 | 7.43 | 7.28 |
| INT4 g128 colour-matched back to b10 | 7.40 | 7.29 |
- Result: the hypothesis is refuted on these clips. Synthetic colour shifts lower sync slightly (caveat: my edits may add edge artefacts), and colour-correcting INT4 leaves its gain intact. The INT4 sync gain is therefore not explained by colour; the earlier "colour inflates SyncNet" angle has no support here. The INT4 gain remains unexplained (n=3, one seed).
- Bug: generation rows lost their metrics (dict key clash `quant`); crop/zoom runs were redone in a fixed kernel (see next section). The strips from this run had a bad bbox.
- Wall-time per run (incl. fixed eval overhead): b10 542 s, crop24 377 s, crop32 324 s (log timestamps, demo1 only; descriptive).

## Frontier v2: lower-half latent crop and training-free zoom (10 steps fp16, 3 clips, seed 1247; reference = b10)
Mask.png masks rows 95-225 of 256 (512px rows ~190-450, latent row ~24). Crop start row = first latent row kept.
| config | sec | UNet s | decode s | peak GB | sync | LSE-D | sharp | PSNR vs b10 |
|---|---|---|---|---|---|---|---|---|
| b10 (full) | 442 | 317 | 49 | 10.9 | 6.59 | 7.81 | - | - |
| crop24 | 291 | 189 | 29 | 8.9 | 7.30 | 7.37 | 1.56 | 37.4 |
| crop32 | 243 | 148 | 23 | 8.9 | 0.48 | 12.68 | 1.28 | 36.4 |
| zoom 1.2 | 446 | 324 | 50 | 10.9 | 5.41 | 8.84 | 0.65 | 45.4 |
| zoom 1.4 | 450 | 328 | 50 | 10.9 | 4.64 | 9.64 | 0.65 | 45.0 |
- Zoom (training-free) is refuted: sync drops (-1.2, -2.0) and sharpness does not improve (0.65 vs b10 ~0.58-0.62 baseline range); needs training if at all.
- crop32 cuts into the masked region (starts after the mask top at ~row 24): broken output (grey blob). crop24 starts exactly at the mask edge: 1.5x faster, -2 GB VRAM, but a visible seam at the crop boundary (no context margin), so its sharp/sync increases are suspect (seam edges). Next: crop16/crop8 give 8-16 latent rows of context above the mask (rows must stay a multiple of 8).

## Frontier v3: crops with context margin (10 steps fp16, 3 clips, seed 1247; ref = b10)
| config | sec | UNet s | decode s | peak GB | sync | LSE-D | sharp | PSNR vs b10 | flicker |
|---|---|---|---|---|---|---|---|---|---|
| b10 full | 477 | 347 | 52 | 10.9 | 6.59 | 7.81 | - | - | - |
| crop16 (48 of 64 latent rows) | 369 | 256 | 38 | 8.9 | 6.95 | 7.47 | 0.64 | 44.9 | 0.98 |
| crop8 (56 rows) | 422 | 302 | 45 | 9.9 | 6.48 | 7.89 | 0.60 | 46.4 | 0.94 |
- crop16: seam gone in the strip (demo1), 1.29x end-to-end (UNet -26%, decode -28%), -2 GB VRAM, sync not lower (+0.36; per clip +0.72/+0.41/-0.06), training-free. Plausible mechanism: unchanged upper-face tokens are dropped; the model needs only ~8 latent rows of context above the mask. Descriptive, n=3, one seed.
- crop8 gives less saving (1.13x) with no quality gain over crop16.
- Hypothesis for next test: crop16 composes with 10 steps + W8 (+ TAESD draft mode) for roughly 2.2x+ vs the 20-step default, half the size, 2 GB less VRAM; verify across seeds with the validation protocol.

## Pending: combined-recipe validation (kernel prepared, not run)
notebooks/kaggle/latentsync_combo (id farasatali/latentsync-combo): 20-step default vs 10 steps + W8 + crop16 vs the same + TAESD, 3 clips x seeds 2024/7, with colour-shift metrics. Push blocked 2026-11-27: Kaggle weekly GPU quota (30 h) reached. Re-push when quota resets: `kaggle kernels push -p notebooks/kaggle/latentsync_combo --accelerator NvidiaTeslaT4`.

## Combined recipe on Colab T4 (combo_colab_v1, 2026-11-27)

Recipe: 10 DDIM steps + W8 all-layer weights + lower-half latent crop (S=16). 3 clips x 2 seeds (2024, 7), n=6 per config, free Colab T4. Raw rows: `results/latentsync/combo_colab_v1.csv`. Reference = same-seed base20 output.

| Config | s/clip (mean) | Speed vs base20 | Peak VRAM GB | Weights MB | SyncNet conf | LSE-D |
|---|---|---|---|---|---|---|
| base20 (20 steps, fp16) | 743 | 1.00x | 10.87 | 2418 | 6.41 | 7.99 |
| combo | 357 | 2.08x | 7.74 | 1212 | 6.80 | 7.71 |
| combo + TAESD (draft) | 325 | 2.29x | 7.74 | 1212 | 7.02 | 7.53 |

- Sync is not lower than base (5 of 6 pairs higher for combo). Mouth sharpness ratio 0.61-0.71 vs base (softer); PSNR vs ref ~44-46 dB, LPIPS ~0.01, so the output stays close to base.
- Colour shift in mouth region: combo dL -0.0 to -2.1 (small, darker), TAESD adds da +0.7 to +5.6 (pinker) as seen earlier, so TAESD stays draft-only.
- Caveats: n=6 (3 clips), fp16 base as reference, SyncNet is the same metric family as training, no human study. Measurement/engineering result only; not a publishable novelty claim by itself.

## Fine-tuning plan status (2026-11-27, nothing trained yet)

- Compute: Kaggle GPU weekly quota used; Colab T4 and v5e-1 TPU both refused ("usage limits"); Kaggle TPU v5e-8 smoke test queued (pushed 13:29 UTC, still queued 18:31 UTC).
- Data: unofficial Kaggle HDTF re-uploads (`archithareddyp/hdtf-clips-train-wav2lip`), user-approved for research-only use; licence caveat stays in any write-up.
- Draft code (untested): `notebooks/kaggle/latentsync_ft/` = LoRA r16 on attention + zero-init mouth-gated residual head, mouth-weighted eps-MSE; `merge_lora.py`, `eval_head_patch.py`. Mask convention checked against LatentSync source (UNet mask channel = keep mask; head and loss use 1 - keep) and fixed in the draft.
- Open risks: no face alignment in the draft (full-frame resize to 512), single chip batch 1, TPU memory unverified.
- Colab runs are now one case per run (`notebooks/kaggle/latentsync_case/`, `CASE=seed:clip:config`).

## White / washed-out mouth interior (2026-11-28)

- User-reported defect, visible in LatentSync's own README demo output (checked 800x800 demo at 2x zoom: teeth rendered as a flat white patch, no tooth edges or gaps) and in our own strips (`results/latentsync/strips/strip_demo1.png`: source teeth structure lost in all generated columns including the 20-step default). So it is a base-model defect, not caused by our compression.
- First quantitative attempt FAILED to capture it: the near-white-pixel metric (min channel >= 235 in the changed mouth box) returned 0.0 for both source and outputs on demo1. The defect is flat/low-detail teeth, not clipping. Needs a detail metric (edge/contrast energy inside the bright, low-saturation teeth region vs source).
- Candidate fixes, single clip, seed 11 (n=1, `results/latentsync/fixes_colab_v1.csv`): latent clamp +-4: sync 7.69 vs 7.49, no speed change; CFG 1.0: sync 5.01 (much worse), 1.64x faster; fp32 VAE: run failed (bug, fixed in code, not rerun). None shown to fix the defect yet.
- Second attempt (edge-energy "teeth detail" ratio, output vs source in bright low-saturation pixels): demo1 base20 0.91, clamp4 1.06, CFG1.0 0.90, no frame below 0.5. So neither metric flags the defect on demo1 (n=1 clip, seed 11); the defect is judged by eye so far. A validated detector (e.g. no-reference teeth-flatness vs real HDTF teeth, or a small human rating on HDTF outputs) is still needed before any claim of a fix.

## HDTF pilot (Kaggle T4, 2026-11-28, 1 usable clip of 2)

`results/latentsync/hdtf_pilot_summary.csv`. Clip RD_Radio10_000 (3.2 s, 25 fps): base20 sync 7.66 / 377 s; s10 7.74 / 212 s; s10_w8all 7.81 / 214 s; combo 8.44 / 164 s (2.3x). W8 alone gave no time gain (as expected: dequantize on use); crop16 gave the extra speed. Teeth-detail ratio 1.02 and white-excess 0 for all configs (metric does not discriminate). Clip WDA_RaulRuiz failed once with a download-path race between the two GPU workers (os.makedirs in the weight downloader); retry-once added. KID failed (subset size 200 > 42 images); subset size now scales with clip count. Pipeline works end to end: 16,914 clips / 400 identities found, selection, padding, 2-GPU workers, metrics.

## Combo seed batch on Kaggle T4 (3 demo clips x seeds 11, 23)
Source: results/latentsync/combo2_seeds_kaggle.csv (n=6 pairs, combo vs base20).
- Time: base20 about 715 s, combo about 327 s per clip (2.2x faster); peak VRAM 10.9 GB to 7.7 GB; weights 2418 MB to 1212 MB.
- LSE-C (sync_conf) combo minus base20: +0.64, +0.38, -0.14, +0.42, +0.74, +0.24 (mean +0.38; one pair slightly lower).
- LSE-D: combo lower (better) in 5 of 6 pairs. LPIPS and PSNR vs source about equal (PSNR -0.1 to -1.3 dB).
- Small n, demo clips only; HDTF eval (48 clips) is the test for the claim.

## HDTF evaluation result (Kaggle 2xT4, 2026-11-28/29)
25 of 48 planned clips ran in all 4 configs (23 failed: missing wav asset; budget ended). Pre-registered primary: combo - base20 LSE-C +0.169, 95% CI [0.077, 0.270] -> NON-INFERIOR (margin -0.5), Wilcoxon p=0.0013. LSE-D -0.164. Time 415 -> 184 s, peak 10.8 -> 7.6 GB, size 2418 -> 1212 MB. Cost: PSNR vs source -1.49 dB, sharpness ratio 0.80 (from 10 steps), KID unchanged. Files: results/latentsync/hdtf_eval_summary*.csv, kid.json. Paper P10 results filled.

## Work queue (2026-11-29)
Running/queued on Kaggle: tpu-smoke2 (RUNNING; training memory ladder), hdtf-eval2 (QUEUED; 23 clips that failed on the pad filter, now scaled to 390 px first), improve (QUEUED; demo1-3 seed 11, 7 configs incl. fp32-VAE decode, latent clamp, W4, TAESD; keeps all videos for the white-mouth rating sheet).
Next: (1) white-mouth rating sheet + teeth-flatness check from improve videos; (2) LoRA + mouth-head fine-tune route from the TPU result; (3) low-rank (SVD) compression of UNet linear layers as a dimensionality-reduction test; (4) paper update after hdtf-eval2.

### TPU smoke2 outcome (2026-11-29)
Failed to initialise the TPU ("No ba16c7433 device found", metadata timeouts) after a 14 h queue wait, so no memory ladder. TPU route dropped: queue time and flaky init. Fine-tuning ported to CUDA (notebooks/kaggle/latentsync_ft_gpu): fp16 frozen UNet, fp32 LoRA r16 + mouth head, GradScaler, gradient checkpointing; probes 512/384/256 px and trains at the largest that fits.

## Low-rank (SVD) compression on top of combo (Colab T4, demo1, seed 11, n=1)
Rank = frac x break-even rank on attention/FF Linear layers (min dim >= 320), then W8. results/latentsync/svd_colab_v1.csv.
svd90: params 1267M -> 1199M, size 1212 -> 1148 MB, time unchanged (362 s), PSNR vs source -1.4 dB, LSE-C 8.76 (combo 8.14). svd70: 1064M, 1018 MB, PSNR -1.8 dB, LSE-C 8.46. Memory-only gain, no speed gain, visible fidelity loss; sync goes UP as fidelity goes down (same pattern as W4), so LSE-C alone is not a quality measure. svd50: params 928M, size 889 MB (-27%), time 334 s, PSNR -1.4 dB, but LSE-C falls to 7.42 (below combo 8.14), so 50% is past the usable point. n=1; treat as exploratory/negative.
Also: improve v1 run was contaminated (env flags leaked across cases; base20 demo2/3 OOM). Fixed and re-queued; ft-gpu (LoRA + mouth head) RUNNING.

## Visual check of improve v1 videos (demo1, frames 20/50/80/110/140; results/latentsync/white_mouth_sheet_demo1_v1.png)
Rows: base20, combo*, combo_vae32*, combo_taesd, w4 (*these rows ran with VAE32 and clamp flags leaked on; see contamination note). No white mouth interior appears in these 5 frames for any row, so this sheet does not show the defect either way. W4 (bottom row) shows a visible lighter skin patch with a hard chin/cheek outline (mask boundary) in every frame: W4 is visually broken even though its LSE-C (8.7) and sharpness ratio (1.49) are higher. This explains the "unexplained W4 sync gain" as an artefact reward, and it should be reported as a metric-gaming caution, not a result. Colab allowance is exhausted; Colab not used further.

## Per-layer weight sensitivity (Colab CPU, 520 weight tensors >= 100k params, scripts/latentsync/layer_sensitivity.py)
Mean relative Frobenius error by layer type (W8 per-channel / W4 group-128 / SVD at 90%, 70%, 50% of break-even rank):
- conv (64 tensors, 564M params): W8 0.011, W4 0.125 (no SVD run). Worst W4 layers are conv1/conv2 of up_blocks.3 and down_blocks.0 resnets (0.15 to 0.18).
- attention to_q/k/v/out (288 tensors, 236M params): W8 0.005, W4 0.088, SVD90 0.34-0.36, SVD70 0.44-0.47, SVD50 0.56-0.59.
- feed-forward ff.net.0/2 (72 tensors, 376M params): W8 0.006-0.007, W4 0.092-0.098, SVD90 0.30, SVD70 0.43-0.45.
- proj_out (36 tensors, 31M): SVD90 0.14, SVD70 0.20 (only low-rank layer type); proj_in is high-rank (SVD90 0.38).
- temporal modules: W4 0.079 vs 0.109 non-temporal.
Reading: (1) W8 error is under 1.1% everywhere, which supports W8 as the safe default. (2) The UNet linear weights are close to full rank: even 90% of the break-even rank discards about a third of the weight norm, which explains why SVD cost 1.4 to 1.8 dB PSNR for a 5 to 16% size cut; the exception is proj_out, too small to matter. (3) W4 error is largest in the outer, high-resolution conv blocks, and W4 produced the visible mask-boundary artefact. Hypothesis to test on GPU: mixed precision (W4 for attention + feed-forward + temporal, W8 for conv), about 490M params at 4 bit, expected size about 1.0 GB vs 1.2 GB. Not tested yet.
Raw per-layer CSV stayed on the Colab CPU runtime (not downloaded); rerun the script to regenerate (3 minutes).

## Teeth-flatness detector on Colab CPU (scripts/latentsync/teeth_flatness.py): NOT VALIDATED
MediaPipe face-landmarker inner-lip polygon + bright/low-saturation pixels + interior Sobel detail. It found the mouth in only 0-32 of the sampled frames per video (0 for the generated demo1 videos, 1 for w4), and the detail scores of the README demos (d7 35.6, d8 23.0, d9 46.9, d10 23.3, d1 33.9 on 3 frames) overlap the one real HDTF clip (37.5 on 5 frames). It does not separate the defect from normal teeth, so no detector claim is made; human rating of a side-by-side sheet remains the plan.
## Mixed precision option added
quant "mixed" = W4 g128 on Linear layers, W8 on convolutions; config combo_mixed in notebooks/kaggle/latentsync_case/main.py. Not run yet (needs a GPU slot).

## FINAL HDTF result, all 48 clips (results/latentsync/hdtf_eval_all48_summary*.csv)
First pass 25 clips + rerun of 23 (pad-filter bug: source frames larger than 640 px; fixed by scaling to 390 px first). Pre-registered primary: combo - base20 LSE-C +0.145, 95% CI [0.071, 0.221], Wilcoxon p=0.0002 -> NON-INFERIOR (margin -0.5). LSE-D -0.127. Time 400 -> 175 s (2.28x), peak 10.8 -> 7.6 GB, size 2418 -> 1212 MB. PSNR vs source -1.31 dB, LPIPS +0.0008, mouth sharpness ratio 0.78 (from the 10 steps), KID unchanged. Paper P10 updated to 48 clips.

## Clean improve run on Kaggle T4 (demo1-3, seed 11; results/latentsync/improve_demo_kaggle_v2.csv)
Env flags no longer leak. fp32-VAE decode (base20_vae32/combo_vae32): sync unchanged (e.g. demo1 7.41 vs 7.43), time +8 to +13%, so no benefit for sync/speed; its effect on white teeth cannot be judged because none of these videos show the defect. Latent clamp 4: LSE-C +0.26/+0.62/+0.37 over base20 with PSNR -0.2/-0.6/-0.3 dB, mouth sharpness ratio 0.58-0.71 (softer): a sharpness-for-sync trade, not a fix. W4: PSNR 37.4/36.5/41.2 vs combo 41.2/40.2/42.0 (a 1 to 5 dB drop) while LSE-C rises: confirmed damaged. TAESD: fast (281 s) with LSE-C up, but pinker (draft only).
## LoRA + mouth-head fine-tune on GPU (latentsync-ft-gpu): TRAINED
512 px, 16 frames, batch 1, fp16 frozen UNet, fp32 LoRA r16 (288 layers) + MouthHead, GradScaler, gradient checkpointing: peak 9.2 GB on a T4, about 15 s/step, 1500 steps in 6.2 h, loss (single-timestep, noisy) 0.22 first 50 steps, 0.11 mid, 0.10 last 50. Output lora_head.pt 30 MB (on Kaggle as kernel output). Evaluation kernel latentsync-ft-eval pushed: merges LoRA into the UNet and compares base20, combo, combo_ft, combo_ft_nohead, base20_ft on demo1-3.

## Mixed precision (W4 linear g128 + W8 conv) with combo, 2026-12-01
Kaggle latentsync-mixed, demo1-3, seed 11 (results/latentsync/mixed_kaggle.csv). Weights 2418 -> 900 MB, peak 10.9 -> 7.4 GB, 800 -> 365 s per clip (slow-T4 run). LSE-C higher than 20-step default on all 3 clips (+0.82, +0.67, +0.10), LSE-D lower. PSNR vs source -0.45, -1.57, -0.36 dB. Mouth crops (mixed_demo2_base_vs_mixed.png) show no obvious skin patch on demo2 (demo1 crop missed the face). n=3: exploratory; the W4 sync-gain caution still applies. Next: run on HDTF clips before claiming.

## LoRA + mouth-head fine-tune EVALUATION: NEGATIVE (2026-12-01, results/latentsync/ft_eval_kaggle.csv)
Merged 288 LoRA layers (scale 1.0, W += B@A, verified consistent with training form) into the UNet; demo1-3, seed 11. Fine-tuned models destroy lip sync: LSE-C 1.5/0.6/1.1 (combo_ft) vs 8.1/6.0/5.1 (combo), LSE-D ~12-14 vs ~7-9, PSNR vs source down 2-8 dB (demo2 32.0 vs 40.2). Removing the mouth head changes nothing (combo_ft_nohead ~ combo_ft), so the damage comes from the LoRA weights themselves. base20_ft equally bad, so not a crop/W8 interaction. Training loss fell 0.22 -> 0.10 but is a noisy single-timestep value and says nothing about inference. Likely causes (untested): train/inference mismatch (training used full-frame resize, no face alignment, low-res Wav2Lip re-upload clips), lr 1e-4 at batch 1 for 1500 steps, no audio-conditioning drop. Conclusion: this fine-tune is NOT an improvement and is not reported as one. Do not publish; a retrain would need inference-matched preprocessing and a validation check on sync every few hundred steps.

## Mixed precision on all 48 HDTF clips (2026-12-02; results/latentsync/hdtf_mixed_summary.csv, kid_mixed.json)
Kaggle latentsync-hdtf-mixed (T4 x2, 48/48 ok), paired against base20 and combo rows of hdtf_eval_all48_summary.csv. combo_mixed: LSE-C 8.82 (base20 8.72, combo 8.87), LSE-D 6.16, 169 s, 7.3 GB, 900 MB weights, PSNR 40.14 (base 40.65, combo 39.34), LPIPS 0.0066 (base 0.0087, combo 0.0095). Paired: mixed-base LSE-C +0.103 [0.016, 0.191] p=0.047; mixed-combo -0.043 [-0.100, 0.015] p=0.096 (equal). PSNR mixed-base -0.51 [-0.95,-0.07]; mixed-combo +0.80 [0.38,1.22]. KID unchanged (2.7e-4). Caveats: videos not kept (run deletes mp4) so no visual check on HDTF; lower LPIPS unexplained (could mean the mouth region moves less); one exploratory extra config after the pre-registered analysis; speed gain over combo is within session noise.

## Colab T4 white-mouth demo, batch 1 (2026-12-02)
Clips d7, d8 (6 s, seed 11, CFG 1.5), base20 vs combo_mixed. Data: results/latentsync/colab_white_batch1.csv.
- White-mouth metric = 0.0 for every row (source and outputs): these clips do not show the artifact, so no fix can be demonstrated on them.
- combo_mixed is 2.2x faster (746 s -> 340 s); LSE-C 9.47 vs 9.29 (d7), 9.40 vs 9.53 (d8): comparable, 2 clips only.
- PSNR vs source drops 31.7 -> 23.4 (d7) and 37.6 -> 24.5 (d8); LPIPS roughly doubles (0.03 -> 0.06, 0.02 -> 0.04). Large visible-difference signal, consistent with 4-bit weights changing the face; needs a visual check of out_*_d7/d8.mp4 before any claim. Contradicts the lower-LPIPS result on the 48 HDTF clips (different reference), so treat both as unexplained.
- Videos are on the Colab VM only (not in repo); batch 2 (d9, d10) pending.

### Colab batch 2 (d9, d10, d7 extras) – partial, 2026-12-02
Data: results/latentsync/colab_white_batch2.csv. 10-step recipes (combo, combo_mixed, combo_vae32) are ~2.3x faster than base20 (about 310-370 s vs 725-745 s) with LSE-C at or above base20 on d9/d10/d7 (single seed, 3-4 clips: no inference).
- PSNR vs source on d7/d8 is ~24 dB for ALL 10-step recipes (combo 24.36, combo_vae32 24.36, combo_mixed 23.35) vs 31.7 for base20. combo (8-bit) matches combo_mixed (4-bit), so the PSNR drop on d7/d8 comes from the 10-step + crop16 path, not from W4. On d9/d10 the drop is only 2-3 dB. Cause unexplained; needs a visual check.
- The white-mouth metric is inconsistent: white_src differs between runs of the same source (d9: 0.19 vs 0.03; d10: 0.14 vs 0.0). Do not use it as evidence until its computation is checked. No white-mouth fix is demonstrated.
- Operational: an accidentally run cleanup cell deleted the checkpoints mid-batch; setup was rerun. Colab tab loss did not stop the VM.
- Visual check (Colab, d7, frames 40 and 100; source / base20 / combo / combo_mixed side by side): no visible degradation in combo or combo_mixed; mouths natural, teeth and lip detail similar, colours match. Only 2 frames of 1 clip, so this is a sanity check, not evidence. The ~24 dB PSNR on d7/d8 for the 10-step recipes is therefore not visible at this scale (possible small spatial or colour shift); still unexplained. d7 base20_clamp4: LSE-C 9.26, 736 s, PSNR 31.4 (like base20).

### Colab white-mouth demo: final status (2026-12-02)
All 14 planned cases ran (d7-d10; 4 in batch 1, 10 in batch 2; CSVs in results/latentsync/colab_white_batch{1,2}.csv). Single seed (11), 4 clips, 6 s each: descriptive only.
- Speed: 10-step recipes (combo, combo_mixed, combo_vae32) take 305-371 s vs 722-746 s for 20-step base20/clamp4 (about 2.2-2.4x faster on a free T4).
- Sync (LSE-C, 10-step vs base20): d7 9.34-9.47 vs 9.29 (higher); d8 9.36-9.41 vs 9.53 (lower by 0.12-0.17); d9 9.27 vs 9.17 (higher); d10 9.17 vs 8.79 (higher). So parity holds on 3 of 4 clips and is slightly below on d8; this corrects an earlier 'at or above on every clip' statement.
- White-mouth: not demonstrated. The metric disagrees with itself on the same source across runs (d9 0.19 vs 0.03; d10 0.14 vs 0.0); needs its computation checked before use.
- Visual: d7 frames 40/100 show no visible degradation for combo/mixed.
- Not done: Google Drive checkpointing (needs the user's OAuth click), downloading videos off the VM (they are lost when the runtime ends), a second seed, any claim of a quality gain.
