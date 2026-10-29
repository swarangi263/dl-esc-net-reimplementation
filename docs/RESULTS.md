# Results

Zero-shot mIoU (%), ViT-L/14.

| Model | Eval method | A-150 | PC-459 | PC-59 | PAS-20 | PAS-20b |
|---|---|---|---|---|---|---|
| ESC-Net (paper) | — | 41.8 | 27.0 | 65.6 | 98.3 | 86.3 |
| CAT-Seg (paper) | sliding window | 37.9 | 23.8 | 63.3 | 97.0 | 82.5 |
| Ours: run 1 (class softmax, no clipping, `best.pth`) | single pass | 28.21 | 15.18 | 56.77 | 96.40 | 77.87 |
| Ours: run 1 (class softmax, no clipping, `best.pth`) | sliding window | 29.16 | 15.31 | 57.59 | 96.34 | 78.67 |
| Ours: run 2 (spatial softmax, clipping, `best.pth`) | single pass | 27.53 | 15.15 | 54.10 | 95.98 | 76.43 |
