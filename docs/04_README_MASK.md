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

## 1. Design

| File | What |
|---|---|
| `models/mask_decoder.py` | `MaskDecoder`, `default_skip_layers` (Section 3.6) |
| `models/clip_encoder.py` | `encode_image_multilevel`: F_v plus the intermediate CLIP layers used as skips (the ViT blocks run one at a time so their outputs can be captured) |
| `models/escnet.py` | `ESCNet`, the full model (Figure 2): `encode` → 4 × `esc_block` → decoder, plus `from_config`, `predict` and `parameter_groups` (Sec. 4.3) |

### What follows the paper

- **Upsampling is bilinear interpolation followed by 3×3
  convolutions.** It is U-Net-like, with CLIP image-encoder features
  as skip connections.
- **Optimizer:** AdamW, with lr 2e-6 for the CLIP encoder and SAM
  parts and 2e-4 for everything else (Sec. 4.3); `train.py` builds it
  from `ESCNet.parameter_groups()`.
  `ESCNet.parameter_groups()` makes exactly these two groups:
  - **2e-6:** CLIP attention Q/V weights (the only CLIP weights that
    train, as in CAT-Seg), the SAM prompt encoder and the 4 SAM
    two-way blocks.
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
   768 or 1024). Each skip is processed **once per image** and shared
   across all classes. `decoder.skip_upsample` sets how:
   - `bilinear` (runs 4, 5): 1×1 conv to 32 or 16 channels at the CLIP
     grid, then bilinear upsampling;
   - `catseg` (ablation P, runs 6, 7): CAT-Seg's learned
     ConvTranspose2d (×2, ×4; widths 256, 128), then a 3×3 conv + ReLU.
4. **GroupNorm (16 channels per group) + ReLU** after each 3×3 conv.
5. **CLIP runs in fp32.** OpenAI CLIP loads fp16 weights on CUDA, which
   can't be fine-tuned reliably with lr 2e-6, so `ESCNet` calls
   `clip_encoder.model.float()`.
6. **The loss is not part of the model.** The paper doesn't state it;
   `train.py` uses CAT-Seg's per-pixel binary cross-entropy over the
   classes on logits upsampled to the label size (ignore 255).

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
import torch
import yaml
from models import ESCNet
from datasets.coco_stuff_labels import TRAIN_CLASS_NAMES

config = yaml.safe_load(open("configs/escnet.yaml"))
model = ESCNet.from_config(config, device="cuda", clip_model="ViT-B/16")

out = model(images, TRAIN_CLASS_NAMES)        # out["logits"]: [B, 171, 84, 84]
pred = model.predict(images, ["dog", "grass", "sky"])   # any class list
optimizer = torch.optim.AdamW(model.parameter_groups(2e-6, 2e-4), weight_decay=1e-4)
```

---

## 2. Hyperparameters

Source: **paper** = stated in the ESC-Net paper; **not in paper** =
implementation choice.

| Key | Value | Source | Why | Suggested |
|---|---|---|---|---|
| Decoder type | bilinear upsampling + 3×3 conv, U-Net style with CLIP skips | paper, Sec. 3.6 | — | — |
| `data.image_size` | **336** | paper, Sec. 4.3 | "The input image is resized to 336×336" | 336 |
| `clip.backbone` | ViT-L/14@336px (config default); ViT-B/16 also supported | paper, Table 1 | The paper reports both | ViT-B/16 for ablations, ViT-L/14@336px for full runs |
| `clip.fine_tune_attention` | **true** | paper, Sec. 4.3 | "fine-tune the attention layers of CLIP's image and text encoders"; Q/V weights only, as CAT-Seg | true |
| `optimizer.type` | **AdamW** | paper, Sec. 4.3 | — | AdamW |
| `optimizer.lr_pretrained` | **2e-6** | paper, Sec. 4.3 | CLIP encoder + SAM blocks (we include the SAM prompt encoder, which is part of SAM) | 2e-6 |
| `optimizer.lr_new` | **2e-4** | paper, Sec. 4.3 | Rest of the model | 2e-4 |
| `optimizer.weight_decay` | **1e-4** | not in paper (CAT-Seg) | Not stated | 1e-4 |
| `decoder.decoder_dims` | **[128, 64, 32]** | not in paper | Stem width, then one width per stage; small because decoding runs B·Nc times | [128, 64, 32]. Lower to [64, 32, 16] if out of memory. |
| `decoder.skip_dims` | **[32, 16]** | not in paper | 1×1 projection width of each CLIP skip | [32, 16] |
| `decoder.skip_upsample` | **catseg** (`escnet.yaml`, runs 6, 7), **bilinear** (runs 1–5) | not in paper | See design decision 3 | catseg (run 6 confirmed ablation P) |
| `decoder.skip_layers` | **null** = auto (2/3, 1/3 depth): ViT-B (8, 4), ViT-L (16, 8) | not in paper | Spread over CLIP's depth; deeper layer to the coarser stage | auto |
| `esc.class_chunk_size` / `esc.checkpoint_chunks` | **16** / **true** | not in paper | Memory only, same output: with 16 / true, the decoder runs 16 classes per call and recomputes them in the backward pass. Exact because each class is decoded independently. Shared with the SAM and VLF blocks. | 16 / true (ViT-L/14 runs out of memory without chunking; training without checkpointing runs out of memory). `null` (all classes at once) is faster and fits ViT-B/16. |
| Upsampling stages | 2 (×4 total) | not in paper | Implied by the 2 skip layers | — |
| Normalisation / activation | GroupNorm (16 ch/group) / ReLU | not in paper | Batch-independent (each class is decoded separately) | — |
| Training loss | per-pixel binary cross-entropy (`train.py`) | not in paper (CAT-Seg) | The paper doesn't state its loss | — |

The values for the earlier stages are in `01_README_PPG.md`,
`02_README_SAM.md` and `03_README_VLF.md`.

---

## 3. Testing

`scripts/smoke_test.py` ([`JOBS.md`](JOBS.md) Section 1) checks the
decoder in both `skip_upsample` modes on synthetic inputs (shapes,
class chunking, classes decoded independently, skips used). With
`--full` it builds the whole model from a config and checks SAM weight
loading, zero-initialised correlation heads, output shapes, a finite
training loss, gradients in both learning-rate groups and `predict()`.
Training and evaluation are in [`JOBS.md`](JOBS.md) Section 4 and
[`SETUP.md`](SETUP.md) Section 6.
