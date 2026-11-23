# Results

Zero-shot mIoU (%). Full runs: 80k iterations, batch 4. Runs 1 and 2
use ViT-L/14 (224px CLIP, position embeddings interpolated to 336);
runs 3–7 use ViT-L/14@336px.

| Model | Eval method | A-150 | PC-459 | PC-59 | PAS-20 | PAS-20b |
|---|---|---|---|---|---|---|
| ESC-Net (paper) | — | 41.8 | 27.0 | 65.6 | 98.3 | 86.3 |
| CAT-Seg (paper) | sliding window | 37.9 | 23.8 | 63.3 | 97.0 | 82.5 |
| CAT-Seg ViT-L, released weights, our data (re-evaluated) | sliding window | 37.79 | 23.76 | 61.93 | 96.97 | 82.45 |
| Ours: run 1 (class softmax, no clipping, `best.pth`) | single pass | 28.21 | 15.18 | 56.77 | 96.40 | 77.87 |
| Ours: run 1 (class softmax, no clipping, `best.pth`) | sliding window | 29.16 | 15.31 | 57.59 | 96.34 | 78.67 |
| Ours: run 2 (spatial softmax, clipping, `best.pth`) | single pass | 27.53 | 15.15 | 54.10 | 95.98 | 76.43 |
| Ours: run 3 (class softmax, clipping, ViT-L/14@336px, `best.pth` = 80k) | single pass | 28.11 | 14.87 | 55.72 | 96.36 | 77.40 |
| Ours: pilot (class softmax, no clipping, ViT-L/14, pre-norm VLF, Q/V tuning; stopped at 24.7k of 80k, `best.pth` = 20k) | single pass | 28.07 | 15.27 |  |  |  |
| Ours: run 4 (class softmax, clipping, ViT-L/14@336px, dense last layer, pre-norm VLF, Q/V tuning, VLF width 384, `best.pth` = 65k) | single pass | 33.26 | 16.86 | 57.83 | 97.03 | 79.77 |
| Ours: run 4 (same checkpoint) | sliding window | 34.23 | 17.48 | 58.82 | 96.67 | 79.93 |
| Ours: run 5 (run 4 + raw F_v, `best.pth` = 80k) | single pass | 33.35 | 16.92 | 57.92 | 96.88 | 78.95 |
| Ours: run 6 (run 5 + CAT-Seg skip upsampling, `best.pth` = 75k) | single pass | 34.18 | 17.36 | 58.53 | **97.08** | 79.77 |
| Ours: run 6 (same checkpoint) | sliding window | 35.04 | 17.95 | 59.29 | 96.67 | 79.68 |
| Ours: run 7 (run 6 + CAT-Seg augmentation + per-class SAM features in the VLF, `best.pth` = 75k) | single pass | 34.79 | 17.72 | 59.99 | 96.47 | 79.78 |
| Ours: run 7 (same checkpoint) | sliding window | **36.21** | **18.10** | **61.07** | 96.42 | **79.99** |

Runs 1–3 use a post-norm VLF (`x = norm(x + attn(x))`), the
standard CLIP last layer (no dense features), fine-tune all CLIP
attention parameters and run the VLF at the CLIP width (768).
Run 4 uses a dense CLIP last layer, pre-norm VLF, CLIP Q/V weights
only, `vlf.dim` 384 (~454M parameters, paper 451.3M) and L2-normalised
F_v into the SAM blocks and VLF. Its best COCO-Stuff val mIoU is 47.93.
Sliding window (CAT-Seg's protocol, used by both papers) adds about
1 point on A-150 and PC-59 and 0.6 on PC-459, as for run 1; the
remaining gap to ESC-Net is 7.6 (A-150), 9.5 (PC-459) and 6.8 (PC-59).

Run 5 is run 4 with raw (not L2-normalised) F_v into the first SAM
block and VLF (ablation O; `clip.normalize_vision_input` false, kept
in all later runs). It matches run 4: COCO val 47.91 (best
at 80k, flat at 47.6–47.9 from 50k) vs 47.93; single pass vs run 4:
A-150 +0.09, PC-459 +0.06, PC-59 +0.09, PAS-20 −0.15, PAS-20b −0.82.
All but PAS-20b are within noise. As at B/16 (O: +0.27 A-150), raw F_v
makes no difference, so run 5 was not evaluated with the sliding
window. Training: one 43 h job,
1.87 s/it, 14.4 GB. Logs:
`logs/run5-vitL14-336px-softmaxClass-clip-vlf384-rawfv-batch4/`.

Run 6 is run 5 with CAT-Seg's skip upsampling in the decoder (ablation
P; `decoder.skip_upsample` "catseg": learned ConvTranspose2d x2 / x4
instead of 1x1 conv + bilinear resize; `configs/escnet.yaml` with
`data.augment: false` and `sam_block.per_class_vlf: false`).
It was our best run before run 7: COCO val 48.78 (best at 75k, 48.75 at 80k) vs
47.91 for run 5. Single pass vs run 5: A-150 +0.83, PC-459 +0.44,
PC-59 +0.61, PAS-20 +0.20, PAS-20b +0.82. Sliding window vs run 4
(the previous main result): A-150 +0.81, PC-459 +0.47, PC-59 +0.47,
PAS-20 0.00, PAS-20b −0.25. Since run 5 matched run 4, the gain comes
from the skip upsampling. The gain is spread over many classes
(better / worse than run 5 by > 0.5: A-150 76 / 29, PC-459 114 / 73,
PC-59 36 / 6), but PC-459 still has the same 178 classes at 0, so the
skips sharpen masks of classes the model already finds rather than
adding new ones. Remaining gap to ESC-Net (sliding window): 6.8
(A-150), 9.1 (PC-459), 6.3 (PC-59); to the CAT-Seg ViT-L
re-evaluation: 2.8, 5.8, 2.6. Training: one ~43 h job, 1.88 s/it,
14.5 GB. Run by Ananya. Logs:
`logs/run6-vitL14-336px-softmaxClass-clip-vlf384-rawfv-catsegskips-batch4/`.

Run 7 is run 6 with CAT-Seg's training augmentation (`data.augment`:
shortest edge to 384, random 384 crop, colour jitter, flip, image then
resized to 336) and per-class SAM features in the VLF (ablation L,
`sam_block.per_class_vlf`; `configs/escnet.yaml`). COCO val 47.74
(best at 75k, 47.71 at 80k) vs 48.78 for run 6, so COCO val is lower
even though the zero-shot scores are higher. Single pass vs run 6: A-150 +0.61, PC-459 +0.36, PC-59 +1.46,
PAS-20 −0.61, PAS-20b +0.01 (better / worse than run 6 by > 0.5:
A-150 65 / 54, PC-459 106 / 111, PC-59 33 / 16, PAS-20 0 / 8, PAS-20b
10 / 7). The PC-59 gain is real: about half comes from *food* (+29.2),
but it is still ~+1.0 without it. PC-459 has 171 classes at 0 (178 for
run 6). Sliding window (bf16, as for run 6) vs run 6: A-150 36.21 (+1.17),
PC-459 18.10 (+0.15), PC-59 61.07 (+1.78), PAS-20 96.42 (−0.25),
PAS-20b 79.99 (+0.31). Our best on all benchmarks except PAS-20 (run 6
single pass, 97.08); the clear gains are A-150 and PC-59, the rest are
within noise. Remaining gap to ESC-Net (sliding window): 5.6 (A-150),
8.9 (PC-459), 4.5 (PC-59), 1.9 (PAS-20), 6.3 (PAS-20b); to the
CAT-Seg ViT-L re-evaluation: 1.6, 5.7, 0.9, 0.6, 2.5. Bypassing SAM
at test time lowers single-pass A-150 to 32.80 (−1.99; see SAM bypass
below), so run 7 depends on the SAM pathway. Since both changes are made together, their contributions cannot
be separated. Training: one ~46 h job, 1.99 s/it, 17.1 GB. Logs:
`logs/run7-vitL14-336px-catsegskips-aug-perclassvlf-batch4/`.

The pilot (logs/pilot-vitL14-prenorm-qv-20k/) tests pre-norm VLF + Q/V
tuning at L/14 without the dense last layer (standard last block, VLF
at the CLIP width). It is a partial run: the cosine schedule is set
for 80k but training stopped at 24.7k, so `best.pth` (20k, COCO val
43.34) has a high learning rate. It matches runs 1–3, so pre-norm and
Q/V add nothing at L/14 either (as B / B.1 at B/16), and run 4's gain
comes from the dense last layer and/or `vlf.dim` 384.

## CAT-Seg baseline (re-evaluation)

CAT-Seg's released ViT-B (`model_base.pth`, CAT-Seg's `configs/vitb_384.yaml`)
and ViT-L (`model_large.pth`, CAT-Seg's `configs/vitl_336.yaml`) weights,
evaluated with CAT-Seg's own code (detectron2, sliding window, 4 GPUs)
on our benchmark data (`data/eval`). Logs: `logs/catseg-baseline/`.
Run by Ananya.

| Model | A-150 | PC-459 | PC-59 | PAS-20 | PAS-20b |
|---|---|---|---|---|---|
| CAT-Seg ViT-B (paper) | 31.8 | 19.0 | 57.5 | 94.6 | 77.3 |
| CAT-Seg ViT-B (ours) | 31.74 | 18.98 | 56.43 | 94.63 | 77.27 |
| Δ | −0.06 | −0.02 | **−1.07** | +0.03 | −0.03 |
| CAT-Seg ViT-L (paper) | 37.9 | 23.8 | 63.3 | 97.0 | 82.5 |
| CAT-Seg ViT-L (ours) | 37.79 | 23.76 | 61.93 | 96.97 | 82.45 |
| Δ | −0.11 | −0.04 | **−1.37** | −0.03 | −0.05 |

- Four of five benchmarks match the paper to within 0.11, so our
  A-150, PC-459, PAS-20 and PAS-20b data and CAT-Seg's evaluation
  protocol agree with the paper's.
- PC-59 is 1.1–1.4 low for both models. PC-459 uses the same 5,104
  images and matches, so the images are fine; the likely cause is the
  PC-59 label conversion in our data preparation (59-class mapping /
  background handling). Our own PC-59 numbers are probably affected the
  same way: compare them with this re-evaluation, not with the paper.
- A-847 was attempted but did not run (no A-847 data in `data/eval`).
  PAS-20b failed in the combined run and was rerun on its own
  (`eval_*_pas20b.OU`).
- Speed (4 × A100, sliding window): PC-459 7–8 min, PC-59 3.5–4 min,
  A-150 2.5 min, PAS-20 / PAS-20b ~1 min each.

## Ablations

ViT-B/16, 20k iterations, class softmax, clipping, post-norm VLF
(A–H; I–P and F use a pre-norm VLF).
Zero-shot mIoU (%), single pass, iteration 20k (`best.pth` = `last.pth` except E, whose best COCO
val was at 15k; H is evaluated on its 15k `best.pth`). COCO val: COCO-Stuff val mIoU, 500 images.

Each ablation is `configs/escnet.yaml` at ViT-B/16, 20k iterations, with the change in its row; the per-ablation configs are in git history before the `cleanup` branch.

| Run | Change | COCO val | A-150 | PC-459 | PC-59 | PAS-20 | PAS-20b |
|---|---|---|---|---|---|---|---|
| A | Baseline: all CLIP attention parameters fine-tuned | 40.01 | 21.87 | 10.69 |  |  |  |
| B | CLIP Q/V + position embeddings only (CAT-Seg) | 38.82 | 21.73 | 10.33 |  |  |  |
| B.1 | CLIP Q/V only (position embeddings frozen) + PPG alpha 0.2; 4 GPUs × 1 image | 38.66 | 22.26 | 11.11 | 49.28 | 93.01 | 70.45 |
| C | Frozen CLIP | collapsed | — | — | — | — | — |
| D | A + previous block's C'_v&l carried into the next VLF | 39.57 | 23.03 | 11.25 |  |  |  |
| E | D + each class's text feature in the language attention query | 39.80 | 21.61 | 10.61 |  |  |  |
| G | D + dense CLIP last layer (value path, CAT-Seg) | 40.30 | 25.84 | 12.26 |  |  |  |
| H | G + training augmentation (CAT-Seg: resize, 384 crop, color, flip); `best.pth` at 15k | 40.16 | 26.20 | 12.15 |  |  |  |
| I | Dense CLIP last layer + pre-norm VLF + CLIP Q/V weights only (CAT-Seg); no carry | 39.55 | 26.08 | 12.60 |  |  |  |
| J | I + spatial softmax (T 0.05, alpha 0.5) | 39.83 | 26.12 | 12.37 |  |  |  |
| K | I + random-init SAM blocks and prompt encoder (Table 2 (b)) | 39.55 | 25.99 | 12.13 |  |  |  |
| L | I + per-class SAM features in the VLF (`sam_block.per_class_vlf`) | 40.45 | 26.49 | 12.46 |  |  |  |
| M | I + CAT-Seg prompt template ("A photo of a {} in the scene") | 39.55 | 25.74 | 12.17 |  |  |  |
| N | I + 7x7 correlation embedding conv (CAT-Seg; `vlf.corr_kernel` 7) | 38.91 | 26.21 | 11.97 |  |  |  |
| O | I + raw (not L2-normalised) F_v into the first SAM block and VLF (`clip.normalize_vision_input` false; correlation still cosine) | 39.75 | 26.35 | 12.56 |  |  |  |
| F | O + CAT-Seg-sized VLF: width 128, 4 heads, F'_v (3x3 conv + ReLU) and F_l (linear + ReLU) projected to 128 (`vlf.guidance_dim`); 1.17 vs 1.67 s/it, 7.8 vs 9.0 GB | 39.61 | 26.11 | 12.36 |  |  |  |
| P | O + CAT-Seg skip upsampling in the mask decoder: learned ConvTranspose2d (x2 / x4, widths 256 / 128) + 3x3 conv instead of 1x1 conv + bilinear (`decoder.skip_upsample` catseg); same speed and memory (1.67 s/it, 9.1 GB) | 40.61 | 26.97 | 12.45 |  |  |  |

P has the best COCO val and A-150 of the B/16 ablations (+0.86 /
+0.62 over O, +1.06 / +0.89 over I); PC-459 is unchanged (−0.11 vs
O). The A-150 gain is just above the ±0.5 noise level of these runs
(one seed), so it is tested at L/14 in run 6 (run 5 + P), where it
holds: +0.83 A-150, +0.44 PC-459 over run 5.

### SAM bypass (eval only)

A-150, single pass. The trained checkpoint is evaluated with the SAM
pathway disabled (`evaluate.py --bypass`): `no_prompts` zeroes the PPG
prompts before the SAM blocks, `no_sam` skips the SAM blocks
(F'_v = F_v).

| Checkpoint | Normal | `no_prompts` | `no_sam` |
|---|---|---|---|
| J | 26.12 | 24.71 | 26.20 |
| L | 26.49 |  | 25.16 |
| O | 26.35 |  | 26.23 |
| Run 7 (L/14, FP32) | 34.79 | 33.52 | 32.80 |

Pretrained SAM adds nothing in our model: K (random init) matches I,
and skipping the SAM blocks in J leaves A-150 unchanged. The paper
reports +13.4 A-150 from pretrained SAM (Table 2). With per-class
features (L) the model uses the SAM pathway (−1.3 without it), but L
is within noise of I. Run 7 (per-class features at L/14) relies on SAM
most: −1.99 without the SAM blocks and −1.27 with the prompts zeroed,
spread over many classes (worse / better by > 0.5: 86 / 39 and 87 / 34;
largest drops: pool table −51 without SAM, stairway −16 without
prompts). This shows that the
trained model uses SAM and its prompts, not that pretrained SAM beats a
model trained without it. Logs: `eval_a150_bypass_no_sam.OU`,
`eval_a150_bypass_no_prompts.OU` in the run 7 log folder.

### SAM input scale (one-off check, script not kept)

20 A-150 images, ESC block 1. Up to N, F_v was L2-normalised before
the first SAM block (~0.04 per channel vs ~0.43 raw), so the image
part of the SAM input was small next to the prompts. Image share =
rms(proj_in(F_v)) / rms(proj_in(F_v) + dense prompt); "change" is the
relative change of the SAM output when that input is zeroed.

| Checkpoint | proj_in(F_v) rms | Image share | Change, no image | Change, no prompts |
|---|---|---|---|---|
| J, fresh init | 0.037 | 0.27 | 0.31 | 1.18 |
| J, trained | 0.052 | 0.38 | 0.49 | 1.43 |
| Run 4 (L/14), trained | 0.17 | 0.90 | 0.83 | 0.73 |
| O, trained | 0.53 | 0.97 | 1.05 | 0.20 |

O fixes the scale (SAM now uses the image), but mIoU and the
`no_sam` gap are unchanged: the scale was not what keeps SAM from
helping. With class softmax only ~12% of classes get a PPG prompt.
