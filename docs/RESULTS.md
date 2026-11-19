# Results

Zero-shot mIoU (%). Full runs: 80k iterations, batch 4. Runs 1 and 2
use ViT-L/14 (224px CLIP, position embeddings interpolated to 336);
runs 3 and 4 use ViT-L/14@336px.

| Model | Eval method | A-150 | PC-459 | PC-59 | PAS-20 | PAS-20b |
|---|---|---|---|---|---|---|
| ESC-Net (paper) | — | 41.8 | 27.0 | 65.6 | 98.3 | 86.3 |
| CAT-Seg (paper) | sliding window | 37.9 | 23.8 | 63.3 | 97.0 | 82.5 |
| Ours: run 1 (class softmax, no clipping, `best.pth`) | single pass | 28.21 | 15.18 | 56.77 | 96.40 | 77.87 |
| Ours: run 1 (class softmax, no clipping, `best.pth`) | sliding window | 29.16 | 15.31 | 57.59 | 96.34 | 78.67 |
| Ours: run 2 (spatial softmax, clipping, `best.pth`) | single pass | 27.53 | 15.15 | 54.10 | 95.98 | 76.43 |
| Ours: run 3 (class softmax, clipping, ViT-L/14@336px, `best.pth` = 80k) | single pass | 28.11 | 14.87 | 55.72 | 96.36 | 77.40 |
| Ours: pilot (class softmax, no clipping, ViT-L/14, pre-norm VLF, Q/V tuning; stopped at 24.7k of 80k, `best.pth` = 20k) | single pass | 28.07 | 15.27 |  |  |  |
| Ours: run 4 (class softmax, clipping, ViT-L/14@336px, dense last layer, pre-norm VLF, Q/V tuning, VLF width 384, `best.pth` = 65k) | single pass | 33.26 | 16.86 | 57.83 | **97.03** | 79.77 |
| Ours: run 4 (same checkpoint) | sliding window | **34.23** | **17.48** | **58.82** | 96.67 | **79.93** |

Runs 1–3 use a post-norm VLF (`x = norm(x + attn(x))`), the
standard CLIP last layer (no dense features), fine-tune all CLIP
attention parameters and run the VLF at the CLIP width (768).
Run 4 uses the current `configs/escnet.yaml`: dense CLIP last layer,
pre-norm VLF, CLIP Q/V weights only and `vlf.dim` 384 (~454M
parameters, paper 451.3M). Its best COCO-Stuff val mIoU is 47.93.
Sliding window (CAT-Seg's protocol, used by both papers) adds about
1 point on A-150 and PC-59 and 0.6 on PC-459, as for run 1; the
remaining gap to ESC-Net is 7.6 (A-150), 9.5 (PC-459) and 6.8 (PC-59).

The pilot (logs/pilot-vitL14-prenorm-qv-20k/) tests pre-norm VLF + Q/V
tuning at L/14 without the dense last layer (standard last block, VLF
at the CLIP width). It is a partial run: the cosine schedule is set
for 80k but training stopped at 24.7k, so `best.pth` (20k, COCO val
43.34) has a high learning rate. It matches runs 1–3, so pre-norm and
Q/V add nothing at L/14 either (as B / B.1 at B/16), and run 4's gain
comes from the dense last layer and/or `vlf.dim` 384.

## Ablations

ViT-B/16, 20k iterations, class softmax, clipping, post-norm VLF
(A–H; I–O use a pre-norm VLF).
Zero-shot mIoU (%), single pass, iteration 20k (`best.pth` = `last.pth` except E, whose best COCO
val was at 15k; H is evaluated on its 15k `best.pth`). COCO val: COCO-Stuff val mIoU, 500 images.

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

Pretrained SAM adds nothing in our model: K (random init) matches I,
and skipping the SAM blocks in J leaves A-150 unchanged. The paper
reports +13.4 A-150 from pretrained SAM (Table 2). With per-class
features (L) the model uses the SAM pathway (−1.3 without it), but L
is within noise of I.

### SAM input scale (`scripts/check_sam_scale.py`)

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
