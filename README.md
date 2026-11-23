# ESC-Net Reimplementation

A from-scratch PyTorch reimplementation of **ESC-Net** (*Effective SAM
Combination for Open-Vocabulary Semantic Segmentation*,
[arXiv:2411.14723](https://arxiv.org/abs/2411.14723)).

ESC-Net segments an image into classes given only by their names. It is
trained on COCO-Stuff (171 classes) and tested zero-shot on datasets
with unseen classes (ADE20K, PASCAL-Context, PASCAL VOC). It combines
CLIP's vision-language alignment with SAM's pretrained mask-decoder
blocks: CLIP correlation maps are turned into pseudo point and mask
prompts, which drive SAM's two-way attention blocks.

---

## Pipeline

```
image ──► CLIP image encoder ── F_v ─┐
                                     ├─► correlation C_v&l ─► PPG ─► pseudo points + masks
names ──► CLIP text encoder ─── F_l ─┘                                      │
                                                                            ▼
                                                           SAM prompt encoder (pretrained)
                                                                            │
                         ┌──────────────── ESC block × 4 ───────────────────┤
                         │  SAM block (pretrained two-way attention)        │
                         │  VLF block (Swin spatial + language attention)   │
                         └──────────────────────────────────────────────────┘
                                                    │
                                     U-Net mask decoder (CLIP skips) ─► per-class masks
```

| Stage | Paper | Code | Details |
|---|---|---|---|
| CLIP encoders, correlation (Eq. 1) | Sec. 3.2 | `models/clip_encoder.py`, `models/correlation.py` | — |
| Pseudo Prompt Generator (PPG) | Sec. 3.3, Fig. 3 | `models/ppg.py`, `models/sam_prompt.py` | [`docs/01_README_PPG.md`](docs/01_README_PPG.md) |
| SAM block (Eq. 2) | Sec. 3.4 | `models/sam_block.py` | [`docs/02_README_SAM.md`](docs/02_README_SAM.md) |
| Vision-Language Fusion (VLF) | Sec. 3.5 | `models/vlf.py` | [`docs/03_README_VLF.md`](docs/03_README_VLF.md) |
| Mask decoder, full model | Sec. 3.6 | `models/mask_decoder.py`, `models/escnet.py` | [`docs/04_README_MASK.md`](docs/04_README_MASK.md) |
| Training / evaluation | Sec. 4 | `train.py`, `evaluate.py` | [`docs/JOBS.md`](docs/JOBS.md), [`docs/SETUP.md`](docs/SETUP.md) |

---

## Project Layout

```text
configs/escnet.yaml   all settings of run 7 (final model), each marked [paper], [not in paper] or [CAT-Seg]
configs/run6_*.yaml   the run 6 config
models/               ESC-Net components (see table above)
datasets/             COCO-Stuff and zero-shot benchmark loaders; class lists in datasets/meta/
scripts/              smoke test, visualisations, diagnostics, eval data preparation
jobs/                 PBS job files for NSCC ASPIRE 2A
train.py              training on COCO-Stuff
evaluate.py           mIoU on COCO-Stuff and the zero-shot benchmarks
docs/                 setup, jobs and per-component notes
```

---

## Documentation

| File | Contents |
|---|---|
| [`docs/SETUP.md`](docs/SETUP.md) | NSCC environment, dependencies, running jobs, datasets, evaluation |
| [`docs/JOBS.md`](docs/JOBS.md) | Smoke test, diagnostics, PBS jobs, training |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Zero-shot mIoU of our runs and ablations vs ESC-Net and CAT-Seg |
| [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md) | Who did what |
| [`docs/01_README_PPG.md`](docs/01_README_PPG.md) – [`docs/04_README_MASK.md`](docs/04_README_MASK.md) | Design notes and config choices per component |

Quick start: set up the environment and data ([`SETUP.md`](docs/SETUP.md)
Sections 1–5), run the smoke test and the short training run
([`JOBS.md`](docs/JOBS.md) Sections 1 and 4.1), then train and
evaluate.

---

## Results

Our best model (run 7, ViT-L/14@336px with CAT-Seg skip upsampling,
training augmentation and per-class SAM features in the VLF,
`configs/escnet.yaml`, sliding window) reaches 36.2 mIoU on A-150,
18.1 on PC-459, 61.1 on PC-59, 96.4 on PAS-20 and 80.0 on PAS-20b,
against 41.8 / 27.0 / 65.6 / 98.3 / 86.3 in the paper.
CAT-Seg's released ViT-L weights, evaluated on our data, reach 37.8 /
23.8 / 61.9 / 97.0 / 82.5. Runs, ablations and analysis are in
[`docs/RESULTS.md`](docs/RESULTS.md).

---

## Training Setup

| Setting | Value | Source |
|---|---|---|
| Training data | COCO-Stuff train2017, 171 classes | paper, Sec. 4.1 |
| Input size | 336 × 336 | paper, Sec. 4.3 |
| ESC blocks | 4 | paper, Sec. 4.3 |
| Pseudo prompts per class | N_o = 5 | paper, Sec. 4.3 |
| Optimizer | AdamW, lr 2e-6 (CLIP + SAM), 2e-4 (rest) | paper, Sec. 4.3 |
| CLIP fine-tuning | attention Q/V weights only; last block on the value path (dense) | paper (attention), CAT-Seg (Q/V, dense) |
| Weight decay | 1e-4 | not in paper (CAT-Seg) |
| Gradient clipping | L2 norm of all gradients ≤ 0.01 | not in paper (CAT-Seg) |
| Iterations / batch size | 80,000 / 4 | not in paper (CAT-Seg) |
| Augmentation | shortest edge 384, random 384 crop, colour jitter, flip | not in paper (CAT-Seg) |
| Learning-rate schedule | cosine decay to 0 | not in paper (CAT-Seg) |
| Loss | per-pixel binary cross-entropy over the classes, label 255 ignored | not in paper (CAT-Seg) |
| Mixed precision | bf16 (`train.amp_bf16: true`) | not in paper |
| Class chunking | 16 classes per call, recomputed in backward | not in paper (memory only, same output) |

All values are in `configs/escnet.yaml`. Settings the paper doesn't
give follow CAT-Seg, which ESC-Net builds on.
