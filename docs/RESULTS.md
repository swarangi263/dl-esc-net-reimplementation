# Results

Zero-shot mIoU (%), ViT-L/14.

| Model | Eval method | A-150 | PC-459 | PC-59 | PAS-20 | PAS-20b |
|---|---|---|---|---|---|---|
| ESC-Net (paper) | — | 41.8 | 27.0 | 65.6 | 98.3 | 86.3 |
| CAT-Seg (paper) | sliding window | 37.9 | 23.8 | 63.3 | 97.0 | 82.5 |
| Ours: run 1 (class softmax, no clipping, `best.pth`) | single pass | 28.21 | 15.18 | 56.77 | 96.40 | 77.87 |
| Ours: run 1 (class softmax, no clipping, `best.pth`) | sliding window | 29.16 | 15.31 | 57.59 | 96.34 | 78.67 |
| Ours: run 2 (spatial softmax, clipping, `best.pth`) | single pass | 27.53 | 15.15 | 54.10 | 95.98 | 76.43 |

All runs above use a post-norm VLF (`x = norm(x + attn(x))`).

## Ablations

ViT-B/16, 20k iterations, class softmax, clipping, post-norm VLF.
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
