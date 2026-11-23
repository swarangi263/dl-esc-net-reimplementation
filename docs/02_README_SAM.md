# ESC-Net: SAM Block (paper Section 3.4)

The SAM block takes SAM's **pretrained** mask-decoder transformer block
(a "two-way attention block") and uses it to refine the CLIP image
feature F_v, guided by the pseudo prompts that PPG made (Section 3.3).

```
C_v&l ──► PPG ──► points, masks ──► SAM prompt encoder ──► P_sparse, P_dense
                                                              │
F_v ──► 1x1 conv C→256 ──► + P_dense ──► SAM two-way block ◄──┘
                                          (SA + BCA, per class)
                                               │
                         mean over classes ──► Eq.(2) 1x1 conv 256→C ──► F'_v
```

Related READMEs: `01_README_PPG.md` (Section 3.3), `03_README_VLF.md`
(Section 3.5) and `04_README_MASK.md` (Section 3.6 and the full model).

---

## 1. Design

| File | What |
|---|---|
| `models/sam_block.py` | `SAMBlock`: prompt self-attention, bidirectional cross-attention, Eq. (2) 1×1 conv fusion, class chunking, input checks |
| `models/sam_prompt.py` | `load_sam_checkpoint`, `load_sam_submodule_weights`: the SAM checkpoint (~375 MB) is read **once** and shared by the prompt encoder and all 4 SAM blocks |

### How it works

For every image b and class n (B·Nc pairs, batched in chunks of
`class_chunk_size` classes, see "Memory" below):

1. **Project CLIP to SAM width.** F_v has C = 512 (ViT-B/16) or 768
   (ViT-L/14) channels, but the pretrained SAM block works in 256.
   `proj_in`, a 1×1 conv from C to 256, bridges the two.
2. **Add the dense prompt**, exactly as SAM does
   (`src = image_embedding + dense_prompt`). This gives one image
   embedding per class: `[B·Nc, H·W, 256]`.
3. **Run the SAM two-way block** (`TwoWayAttentionBlock` from
   `segment_anything`):
   - queries = P_sparse (5 point tokens + 1 padding token)
   - query PE = P_sparse (as in SAM)
   - keys = image embedding
   - key PE = `dense_pe`

   Inside it: prompt self-attention SA, then token→image
   cross-attention, an MLP, and image→token cross-attention. This is
   the paper's "SA followed by BCA". The refined **image** tokens are
   the output: (F^n_v)′.
4. **Fuse the classes (Eq. 2).** The paper writes
   `F′_v = Conv([F^1_v; …; F^Nc_v])`. A 1×1 conv over a concatenation
   of Nc maps only works for one fixed Nc, but Nc changes at test time
   (171 for training, then 150, 847, 59, 459 or 20). The only version
   valid for every Nc ties the conv weights across the Nc slots, and
   that equals applying one 1×1 conv to the class **sum**. We use the
   class **mean**, so the scale doesn't depend on Nc:
   `F′_v = Conv1x1_{256→C}(mean_n (F^n_v)′)`. This is also independent
   of class order, which `scripts/smoke_test.py` checks.
5. **Pass F′_v on.** F′_v goes to the VLF of the same block and becomes
   F_v for the next ESC block.

### Design decisions (the paper doesn't specify these)

- **SAM has only 2 pretrained blocks; the paper uses N = 4.** SAM's
  mask decoder (`mask_decoder.transformer.layers`) has exactly 2
  two-way blocks. ESC block i is initialised from SAM layer
  `i mod 2`, i.e. layers 0, 1, 0, 1. Each ESC block gets its own copy,
  fine-tuned separately. SAM layer 0 keeps
  `skip_first_layer_pe=True`, as in SAM.
- **No SAM output tokens.** SAM's IoU token and mask tokens are not
  used, because the paper only mentions prompt tokens.
- **One shared prompt encoder.** All 4 blocks share a single SAM
  prompt encoder. There is only one in SAM.
- **Fine-tuned, not frozen.** The SAM blocks and prompt encoder are in
  the low-learning-rate group, following Sec. 4.3 ("CLIP encoder and
  SAM blocks … 2×10⁻⁶"). `proj_in` and the Eq. (2) conv are new
  layers and use 2×10⁻⁴.
- **Pretrained or random.** `sam_block.pretrained: false` builds the
  "rand init" ablation of Table 2 (b) (our ablation K).
- **Per-class features for the VLF.** With `sam_block.per_class_vlf:
  true` (ablation L, run 7, `escnet.yaml`), `forward_per_class` also returns
  Conv((F^n_v)′) for every class, so the VLF of class n reads its own
  prompted map instead of the class mean. F′_v passed to the next
  block is unchanged.

### Memory: class chunking and gradient checkpointing

The two-way block runs on B·Nc copies of the feature map. That is
171 copies per image in training and 847 or 459 at test time
(A-847, PC-459), too many for one attention call. Two options reduce
memory. **Neither changes the output**; `scripts/smoke_test.py`
checks this.

- **`class_chunk_size`** (config: `16`; `null` = all classes at
  once): with 16, the block processes 16 classes at a time. The class mean of Eq. (2) is a **running sum**
  over the chunks, divided by Nc at the end. It is not a mean of the
  chunk means: with 171 classes the last chunk has only 11 classes,
  and averaging chunk means would give those 11 classes too much
  weight. `null` processes all classes in one call.
- **`checkpoint_chunks`** (config: `true`; ViT-B/16 batch 4 runs out
  of memory on a 40 GB A100 without it): in training,
  each chunk is recomputed during the backward pass instead of keeping
  its activations. This costs extra compute for less memory. It is
  off automatically in eval mode and under `torch.no_grad()`, and
  when `return_per_class=True`.

`return_per_class=True` still returns all per-class maps
`[B, Nc, 256, H, W]`. It holds every class at once, so use it for
inspection or visualization, not in training.

### Input checks

Before running, `SAMBlock._validate` checks that its four inputs fit
together, and raises a `ValueError` with a readable message if not:

- **Shapes:** F_v is `[B, C, H, W]` with the block's C. P_sparse is
  `[B, Nc, T, 256]`, P_dense is `[B, Nc, 256, H, W]` and `dense_pe` is
  `[1, 256, H, W]`, with the same B, Nc and H×W everywhere.
- **Dtype:** all inputs are floating point.
- **Device:** all inputs are on F_v's device.

Without these checks, a mismatch between PPG, the prompt encoder and
the SAM block would only fail deep inside SAM's attention, with a
cryptic reshape error. The prompts are also cast to F_v's dtype, so
the block works under mixed precision (autocast).

### Shapes (ViT-B/16 @ 336, B = 2, Nc = 171)

```
F_v        [2, 512, 21, 21]
P_sparse   [2, 171, 6, 256]
P_dense    [2, 171, 256, 21, 21]
dense_pe   [1, 256, 21, 21]
(F^n_v)'   [2, 171, 256, 21, 21]   (per class, internal)
F'_v       [2, 512, 21, 21]
```

For ViT-L/14, use 768 channels and a 24×24 grid.

---

## 2. Hyperparameters

The **Source** column says where each value comes from:
- **paper**: stated in the ESC-Net paper.
- **SAM**: fixed by the pretrained SAM weights, so it can't be changed
  if you load them.
- **not in paper**: an implementation choice.

| Key / setting | Value | Source | Why | Suggested |
|---|---|---|---|---|
| `esc.num_blocks` (N) | **4** | paper, Sec. 4.3 | "the number of ESC-Blocks N to 4" | 4 |
| `sam_block.pretrained` | **true** | paper, Sec. 3.4, Table 2 (c) | Pretrained SAM blocks are the method's main gain (A-150 goes from 28.4 to 41.8 mIoU vs. random init) | true. Use false only for the Table 2 (b) ablation. |
| SAM embedding dim | 256 | SAM | Pretrained weights | — |
| SAM attention heads | 8 | SAM | Pretrained weights | — |
| SAM MLP dim / activation | 2048 / ReLU | SAM | Pretrained weights | — |
| SAM cross-attention downsample rate | 2 | SAM | Pretrained weights | — |
| `skip_first_layer_pe` | layer 0: true, layer 1: false | SAM | Matches how each pretrained layer was trained | — |
| SAM layer for ESC block i | `i mod 2` (0, 1, 0, 1) | not in paper | SAM has 2 pretrained blocks, the paper needs 4 | Keep. The alternative is (0, 0, 1, 1). |
| `proj_in` (C → 256) | 1×1 conv | not in paper | CLIP width ≠ SAM width | — |
| Eq. (2) fusion | 1×1 conv 256 → C on the class mean | paper Eq. (2), adapted | Tied weights make it valid for any Nc (see Section 1) | — |
| `esc.class_chunk_size` | **16** | not in paper | Memory only; bounds how many classes go through one call. Shared with the VLF blocks and the decoder. | 16 (ViT-L/14 runs out of memory without chunking). `null` (all classes at once) is faster and fits ViT-B/16. |
| `esc.checkpoint_chunks` | **true** | not in paper | Memory only; recompute chunks in the backward pass (training only). Shared with the VLF blocks and the decoder. | true. Without it, ViT-B/16 batch 4 runs out of memory on a 40 GB A100. |
| `sam.model_type` / `sam.checkpoint` | vit_b, `sam_vit_b_01ec64.pth` | not in paper | The decoder architecture is identical for vit_b, l and h; vit_b is the smallest download | vit_b. Try vit_l or vit_h only to compare decoder weights. |
| lr for SAM two-way blocks + prompt encoder | **2e-6** | paper, Sec. 4.3 | "CLIP encoder and SAM blocks … 2×10⁻⁶" | 2e-6 |
| lr for `proj_in`, fusion conv | **2e-4** | paper, Sec. 4.3 | "the rest of the model … 2×10⁻⁴" | 2e-4 |
| Optimizer | **AdamW** | paper, Sec. 4.3 | — | AdamW |

The PPG and prompt-encoder settings (`ppg.*`, `sam.mask_logit_eps`)
are documented in `01_README_PPG.md`.

---

## 3. Testing

`scripts/smoke_test.py` ([`JOBS.md`](JOBS.md) Section 1) checks the
SAM block on synthetic prompts: shapes, pretrained weights loaded
(with `--sam-checkpoint`), class-order invariance (Eq. 2), the
per-class path, and that class chunking and gradient checkpointing
give the same outputs and gradients. `--full` runs it inside the whole
model.

Not verified by the test: whether pretrained SAM helps. That only
shows after training (Table 2 (b) vs. (c)); in our runs it did not
(ablation K, SAM bypass evaluation, [`RESULTS.md`](RESULTS.md)).
