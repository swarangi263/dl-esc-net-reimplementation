# ESC-Net: Vision-Language Fusion, VLF (paper Section 3.5)

VLF refines the correlation map using two kinds of guidance:
- **image guidance:** the SAM-refined feature F′_v from the SAM block
  (`02_README_SAM.md`)
- **text guidance:** the CLIP text features F_l

Its output C′_v&l `[B, Nc, W, H, W]` goes to the next ESC block, or
to the mask decoder after the last block (`04_README_MASK.md`).

```
             (a) vision attention, per class                (b) language attention, per pixel
C^n_v&l ─► 1x1 conv ─► C^n_e ┐
                             ├─ concat ─► Linear (W+C)→W ─► Norm ─► window MHA ─► Norm ─► FFN ─► C^n_v
F'_v ────────────────────────┘                                                              │
                                                     Norm ─► Q = C^n_v, K = V = F_l, linear attention
                                                     (no positional embedding) ─► Norm ─► FFN ─► C'_v&l
```

---

## 1. Design

| File | What |
|---|---|
| `models/vlf.py` | `VisionLanguageFusion`, plus `VisionAttentionBlock`, `WindowAttention`, `LinearCrossAttention`, `LanguageAttentionBlock` and the window helpers (Section 3.5 / Figure 4) |
| `models/escnet.py` | `ESCNet.esc_block` (PPG → prompt encoder → SAM → VLF) and the `correlation_heads` that connect the 4 ESC blocks (Figure 2, "× N") |

### What follows the paper

- **The correlation map is embedded with a 1×1 conv,** from 1 channel
  to W (`corr_embed`). The embedding is concatenated with F′_v and
  passed through a transformer block that uses the **Swin
  Transformer** architecture, "similar to CAT-Seg … for memory
  advantages".
- **All classes run in one batch** ("batch-level parallel operations
  for all classes").
- **Language attention.** F_l is the **key and value**, attention is
  **linear** (Katharopoulos et al. 2020, φ(x) = elu(x) + 1), and
  there's **no positional embedding**. So the result doesn't depend on
  class order and works for any number of classes.
  `scripts/smoke_test.py` checks the first.
- **Block layout follows Figure 4:** Norm → MHA → Norm → FFN, i.e.
  pre-norm with residual connections (as in Swin).

### Design decisions (the paper doesn't specify these)

1. **Window size 7** (the Swin default).
   - A 21×21 grid (ViT-B/16) is exactly 3×3 windows.
   - A 24×24 grid (ViT-L/14) is zero-padded to 28×28, and the padded
     key positions are masked out.
2. **Shifted windows in every second block.** ESC blocks 2 and 4 use
   Swin's shifted windows (shift 3, with the standard SW-MSA mask). The
   4 ESC blocks therefore form two W-MSA/SW-MSA pairs, as in Swin, and
   information can cross window borders. Figure 4 shows a single MHA
   per VLF, so each VLF has one window-attention layer.
3. **Swin relative position bias** inside each window. It's part of
   the Swin architecture the paper refers to.
4. **Head dimension 64** (CLIP's head dimension): W / 64 heads, so 6
   for W = 384. The same head count is used for the language
   attention.
5. **FFN hidden size 4·W with GELU** (the Swin/ViT default).
6. **A linear layer maps the (W + C) concatenation to W** before
   attention. F′_v and F_l keep the CLIP width C; the language
   attention projects F_l from C to W for its keys and values.
7. **How blocks hand the correlation map on.** The paper says C_v&l is
   "progressively refined", but the next block's PPG and VLF read a
   **1-channel** map while VLF outputs **W channels**. Each block
   except the last therefore has a 1×1 conv head (W → 1), and its
   output is **added** to the incoming map:
   `C_v&l(next) = C_v&l + head(C′_v&l)`.
   - The head is **initialised to zero**, so at the start of training
     every PPG sees the original CLIP cosine map, which is the scale
     the PPG temperature of 0.01 was chosen for.
   - The head is trained through the next VLF's `corr_embed`.
   - The last block has no head; its C′_v&l goes to the decoder.

### Shapes (ViT-B/16 @ 336, B = 2, Nc = 171, W = C = 512)

```
C_v&l (in)      [2, 171, 21, 21]
F'_v            [2, 512, 21, 21]
F_l             [171, 512]
C^n_e ; F'_v    [342, 21, 21, 1024]    (2C concat, per class)
C^n_v           [342, 21, 21, 512]
language tokens [882, 171, 512]        (B·H·W pixels × Nc classes)
C'_v&l (out)    [2, 171, 512, 21, 21]
C_v&l (next)    [2, 171, 21, 21]
```

### Parameter count vs. the paper

Each VLF block at width C = 768 (ViT-L/14) has roughly 15 M
parameters, so roughly 61 M across the 4 blocks. The paper reports a
total of **451.3 M** in Table 4. Table 4 sits in Sec. 4.5, whose
experiments all use ViT-L/14, and CLIP ViT-L/14 alone is about 428 M.
That leaves only about 24 M for everything that isn't CLIP, which
suggests the authors ran VLF at a **reduced hidden width**, as
CAT-Seg does. The paper only gives the tensor shapes
C^n_e, C^n_v ∈ R^{C×H×W}, so this code follows those shapes, and the
full ViT-L/14 model comes out at 498.3 M parameters (measured) at
W = C = 768.

`vlf.dim` sets the VLF width W separately from C. W = 384 gives
17.2 M for the 4 VLF blocks and about 454 M in total, close to the
paper's 451.3 M. The paper doesn't give W; the value comes from
Table 4's parameter count; runs 4–7 use 384. Shrinking it further to
CAT-Seg's 128 with guidance projections (ablation F) did not help.

---

## 2. Hyperparameters

Source: **paper** = stated in the ESC-Net paper; **not in paper** =
implementation choice.

| Key | Value | Source | Why | Suggested |
|---|---|---|---|---|
| Corr. embedding | 1×1 conv, 1 → W | paper, Sec. 3.5 | "embedded using a 1×1 convolution" (CAT-Seg's 7×7, ablation N, did not help) | — |
| `vlf.dim` (width W) | **384** | not in paper, implied by Table 4 | Paper total 451.3 M; W = 384 gives ≈ 454 M at ViT-L/14. `null` = CLIP width (512 / 768). | 384 |
| Vision attention type | Swin window attention | paper, Sec. 3.5 | "we structure the transformer block using the Swin Transformer" | — |
| Language attention type | Linear attention, no positional embedding | paper, Sec. 3.5 | Order-agnostic, any Nc | — |
| Block layout | Norm → MHA → Norm → FFN (pre-norm) | paper, Figure 4 | — | — |
| `vlf.window_size` | **7** | not in paper | Swin default; 21 = 3 × 7 | 7. 3 is cheaper; 21 means no windowing for ViT-B. |
| `vlf.shift_every_other_block` | **true** | not in paper | Swin W-MSA / SW-MSA alternation across the 4 blocks | true |
| Relative position bias | on | not in paper | Part of Swin | — |
| `vlf.head_dim` | **64** | not in paper | CLIP's head dim: W / 64 heads (6 for W = 384) | 64. 32 gives the Swin convention, but doubles the attention memory. |
| `vlf.mlp_ratio` | **4.0** | not in paper | Swin / ViT default | 4. Lower it (e.g. 2) to cut parameters and memory. |
| `esc.class_chunk_size` / `esc.checkpoint_chunks` | **16** / **true** | not in paper | Memory only, same output: with 16 / true, VLF runs 16 classes per call and recomputes them in the backward pass. Exact because classes don't interact (language attention reads only F_l as keys / values), so every chunk gets the full F_l. Shared with the SAM blocks and the decoder. | 16 / true (ViT-L/14 runs out of memory without chunking; training without checkpointing runs out of memory). `null` (all classes at once) is faster and fits ViT-B/16. |
| Linear-attention feature map | elu(x)+1, eps 1e-6 | from the paper's citation [18] | Katharopoulos et al. 2020 | — |
| Correlation head between blocks | 1×1 conv C → 1, zero-init, residual | not in paper | See design decision 7 | — |
| lr for all VLF and head parameters | **2e-4** | paper, Sec. 4.3 | New layers | 2e-4 |

---

## 3. Testing

`scripts/smoke_test.py` ([`JOBS.md`](JOBS.md) Section 1) checks the
VLF on synthetic inputs at 21×21 and 24×24 (padded windows): output
shapes, that permuting classes permutes the output, that per-class
F′_v equal to the shared one gives the same output, and that class
chunking and gradient checkpointing give the same outputs and
gradients. Whether the VLF improves the correlation only shows after
training (e.g. Figure 6's per-block activation maps).
