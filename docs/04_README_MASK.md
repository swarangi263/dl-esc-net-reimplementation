# ESC-Net: Mask Prediction Decoder (paper Section 3.6) + Full Model

The decoder turns the last ESC block's refined correlation C′_v&l
`[B, Nc, C, H, W]` into one mask logit map per class. The paper
describes it as "simple upsampling layers of a U-Net architecture,
composed of bilinear interpolation and 3×3 convolution layers",
"employ[ing] CLIP image encoder features as skip connections".

This README also covers `models/escnet.py`, the **full ESC-Net
model** (Figure 2) that connects CLIP, PPG, the SAM blocks, VLF and
the decoder.

```
C'_v&l [B,Nc,C,21,21] ─► 3x3 conv C→128 ─► bilinear x2 ─► concat ─► 3x3 conv →64 ─► bilinear x2 ─► concat ─► 3x3 conv →32 ─► 1x1 conv →1
                                                             ▲                                       ▲
                       CLIP layer 8 ─► 1x1 conv →32 ─► up x2 ┘     CLIP layer 4 ─► 1x1 conv →16 ─► up x4
                                                                                   ▼
                                                                   logits [B, Nc, 84, 84] ─► bilinear ─► [B, Nc, 336, 336]
```

The layer numbers are for ViT-B/16. ViT-L/14 uses layers 16 and 8, a
24 → 96 decoder, and logits of 96×96.

---

## 1. What was added and why

### Files

| File | What | Why |
|---|---|---|
| `models/mask_decoder.py` | `MaskDecoder`, `default_skip_layers` | Section 3.6 |
| `models/clip_encoder.py` (changed) | `encode_image_multilevel`, plus `_encode_image_tokens` with `intermediate_layers`; new properties `num_vision_layers`, `vision_width`, `embed_dim` | The decoder needs **intermediate** CLIP layers as skips. The ViT residual blocks now run one at a time so their outputs can be captured. Existing methods behave exactly as before. |
| `models/escnet.py` | `ESCNet` | The full model (Figure 2): `encode` → 4 × `esc_block` → decoder, plus `from_config`, `predict`, `parameter_groups` and `build_optimizer` (Sec. 4.3) |
| `models/__init__.py` (changed) | Exports `SAMBlock`, `VisionLanguageFusion`, `MaskDecoder`, `ESCNet` | |
| `scripts/test_mask_decoder.py` | Synthetic unit test | Checks shapes, class independence, that skips are used, and gradients |
| `scripts/test_escnet_pipeline.py --stage full` | Real-data test | Full forward, a backward pass with gradients checked in every parameter group, `predict()`, and a few AdamW steps on one batch |
| `jobs/test_mask_decoder.pbs` | PBS job | Runs both tests above |
| `configs/escnet.yaml` (changed) | `decoder:` section; `optimizer:` tagged with its paper source | See Section 2 |

### What follows the paper

- **Upsampling is bilinear interpolation followed by 3×3
  convolutions.** It is U-Net-like, with CLIP image-encoder features
  as skip connections.
- **Optimizer:** AdamW, with lr 2e-6 for the CLIP encoder and SAM
  parts and 2e-4 for everything else (Sec. 4.3).
  `ESCNet.parameter_groups()` makes exactly these two groups:
  - **2e-6:** CLIP attention layers (the only CLIP layers that train,
    as in CAT-Seg), the SAM prompt encoder and the 4 SAM two-way
    blocks.
  - **2e-4:** everything else, i.e. the SAM `proj_in`/fusion convs,
    VLF, the correlation heads and the decoder.
- **Input size 336, N = 4, N_o = 5** and the backbone are all read
  from `configs/escnet.yaml`.

### Design decisions (the paper doesn't specify these)

1. **Two upsampling stages,** 21 → 42 → 84 (4× the CLIP grid). Then
   bilinear up to 336 for the loss or prediction, as one-stage methods
   like CAT-Seg do.
2. **Widths:** a 3×3 stem conv from C to 128 at the grid resolution
   first. Decoding runs once per class (B·Nc maps), so reducing the
   width early keeps memory reasonable. The stages then output 64 and
   32 channels, and a 1×1 head gives 1 logit per class.
3. **Skip layers at 2/3 and 1/3 of CLIP's depth,** deepest first:
   layers 8 and 4 for ViT-B/16 (12 layers), 16 and 8 for ViT-L/14
   (24 layers). The deeper layer feeds the coarser stage, as in a
   U-Net. Skips are the raw transformer tokens of that layer (width
   768 or 1024). Each skip is projected **once per image** with a 1×1
   conv (to 32 or 16 channels), bilinearly upsampled, then shared
   across all classes.
4. **GroupNorm (16 channels per group) + ReLU** after each 3×3 conv.
5. **CLIP runs in fp32.** OpenAI CLIP loads fp16 weights on CUDA, which
   can't be fine-tuned reliably with lr 2e-6, so `ESCNet` calls
   `clip_encoder.model.float()`.
6. **No training loss is part of the model.** The paper doesn't state
   its loss. `test_escnet_pipeline.py` uses per-pixel cross-entropy
   (ignore 255) **only as a smoke test** that gradients flow and one
   batch can be fitted. Choosing the real loss is part of the training
   step, which isn't implemented yet.

### Full-model shapes (ViT-B/16 @ 336, B = 1, Nc = 171)

```
images                 [1, 3, 336, 336]
F_v / F_l / C_v&l      [1, 512, 21, 21] / [171, 512] / [1, 171, 21, 21]
CLIP skips (layers 8,4)[1, 768, 21, 21] x 2
ESC blocks x 4         C'_v&l [1, 171, 512, 21, 21]
logits                 [1, 171, 84, 84]
predict()              [1, 336, 336]   (class index per pixel)
```

### Using the model

```python
import yaml
from models import ESCNet
from datasets.coco_stuff_labels import TRAIN_CLASS_NAMES

config = yaml.safe_load(open("configs/escnet.yaml"))
model = ESCNet.from_config(config, device="cuda", clip_model="ViT-B/16")

out = model(images, TRAIN_CLASS_NAMES)        # out["logits"]: [B, 171, 84, 84]
pred = model.predict(images, ["dog", "grass", "sky"])   # any class list
optimizer = model.build_optimizer(lr_pretrained=2e-6, lr_new=2e-4)
```

---

## 2. Hyperparameters

Source: **paper** = stated in the ESC-Net paper; **not in paper** =
implementation choice.

| Key | Value | Source | Why | Suggested |
|---|---|---|---|---|
| Decoder type | bilinear upsampling + 3×3 conv, U-Net style with CLIP skips | paper, Sec. 3.6 | — | — |
| `data.image_size` | **336** | paper, Sec. 4.3 | "The input image is resized to 336×336" | 336 |
| `clip.backbone` | ViT-L/14 (config default); ViT-B/16 also supported | paper, Table 1 | The paper reports both | ViT-B/16 for quick tests, ViT-L/14 for the paper's main numbers |
| `clip.fine_tune_attention` | **true** | paper, Sec. 4.3 | "fine-tune the attention layers of CLIP's image and text encoders" | true |
| `optimizer.type` | **AdamW** | paper, Sec. 4.3 | — | AdamW |
| `optimizer.lr_pretrained` | **2e-6** | paper, Sec. 4.3 | CLIP encoder + SAM blocks (we include the SAM prompt encoder, which is part of SAM) | 2e-6 |
| `optimizer.lr_new` | **2e-4** | paper, Sec. 4.3 | Rest of the model | 2e-4 |
| Weight decay | PyTorch AdamW default (0.01) | not in paper | Not stated | Keep until training is set up |
| `decoder.decoder_dims` | **[128, 64, 32]** | not in paper | Stem width, then one width per stage; small because decoding runs B·Nc times | [128, 64, 32]. Lower to [64, 32, 16] if out of memory. |
| `decoder.skip_dims` | **[32, 16]** | not in paper | 1×1 projection width of each CLIP skip | [32, 16] |
| `decoder.skip_layers` | **null** = auto (2/3, 1/3 depth): ViT-B (8, 4), ViT-L (16, 8) | not in paper | Spread over CLIP's depth; deeper layer to the coarser stage | auto |
| `esc.class_chunk_size` / `esc.checkpoint_chunks` | **16** / **true** | not in paper | Memory only, same output: with 16 / true, the decoder runs 16 classes per call and recomputes them in the backward pass. Exact because each class is decoded independently. Shared with the SAM and VLF blocks. | 16 / true (ViT-L/14 runs out of memory without chunking; training without checkpointing runs out of memory). `null` (all classes at once) is faster and fits ViT-B/16. |
| Upsampling stages | 2 (×4 total) | not in paper | Implied by the 2 skip layers | — |
| Normalisation / activation | GroupNorm (16 ch/group) / ReLU | not in paper | Batch-independent (each class is decoded separately) | — |
| Training loss | not part of the model; CE in the smoke test only | not in paper | The paper doesn't state its loss | Decide when implementing training |

The values for the earlier stages are in `01_README_PPG.md`,
`02_README_SAM.md` and `03_README_VLF.md`.

---

## 3. How to run the full model (up to the mask decoder) and verify it

Prerequisites are the same as `02_README_SAM.md` §3.1. Also, the SAM-block
and VLF tests (`jobs/test_sam_block.pbs`, `jobs/test_vlf.pbs`) should
pass first.

### 3.1 Run

You can run the whole stage with one job:

```bash
qsub jobs/test_mask_decoder.pbs
```

The log goes to `logs/`, named by job ID (see `qstat -u $USER`).
The job asks for 64 GB of host RAM and 1 GPU. Or run the two steps interactively.

Step 1, the synthetic unit test. It needs no dataset, CLIP or SAM, and
runs on GPU or CPU:

```bash
python scripts/test_mask_decoder.py
```

Step 2, the full model on real data. It runs the forward pass, the
backward pass, `predict()` and 5 AdamW steps on one batch:

```bash
python scripts/test_escnet_pipeline.py --data-root data/coco_stuff164k --stage full --model "ViT-B/16" --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth --batch-size 1 --overfit-steps 5
```

To run the paper's main ViT-L/14 setting instead, drop `--model` (the
config default). It needs more GPU memory, so keep `--batch-size 1`.

### 3.2 What "working" looks like

**Step 1** must end with `MASK DECODER UNIT TEST: PASS`. Key lines:

```
  [ok] ViT-B/16 skips: layers (8, 4)
  [ok] ViT-B/16: logits (2, 5, 84, 84) (4x upsampling)
  [ok] ViT-L/14: logits (1, 2, 96, 96)
  [ok] changing class 0 changes only class 0's logits
  [ok] permuting classes permutes the logits
  [ok] class_chunk_size = 2: same logits
  [ok] checkpoint_chunks: same gradients as without checkpointing
  [ok] skip 0 (CLIP layer 8) affects the output
  [ok] gradient reaches ... (6 lines)
```

**Step 2** must end with `ESC-NET PIPELINE (FULL): PASS`. Check:

- **SAM weights:** `loaded 17/17` for the prompt encoder and `36/36`
  for each SAM block.
- **Parameter report.** ViT-B/16 gives roughly 185 M total. ViT-L/14
  gives roughly 500 M, against the paper's 451.3 M; the difference is
  mostly VLF width (see `03_README_VLF.md`, "Parameter count vs. the
  paper"). The lr 2e-6 and 2e-4 groups should both be non-empty.
- **Shapes:** `logits (decoder) (1, 171, 84, 84)` and
  `predict() (1, 336, 336)`.
- **`loss (smoke test)`** is finite. At initialisation it should be
  around ln(171) ≈ 5.1, and can be somewhat higher.
- **Every `grad ok` line,** covering CLIP attention, the SAM prompt
  encoder, each SAM block's two-way layers and proj/fuse, VLF, the
  correlation heads and the decoder. A `MISSING` line means part of
  the graph is disconnected.
- **Loss over the AdamW steps on one batch should go down,** e.g.
  `5.1 -> 4.6 -> ...`. If it doesn't, the script prints a
  `WARNING`.
- **Peak GPU memory** is printed. If you run out of memory, use a
  smaller `decoder.decoder_dims` or `vlf.mlp_ratio`, or ViT-B/16.

### 3.3 What this does *not* verify

- **Paper accuracy (mIoU).** That needs the training loop: the loss,
  augmentation, schedule, number of iterations, multi-GPU setup and
  checkpointing. None of these are in the paper's Sec. 4.3 except the
  optimizer and learning rates, and none are implemented yet.
- **Evaluation** on ADE20K, PASCAL-VOC and PASCAL-Context. Neither the
  dataset loaders nor the mIoU metric exist yet.
