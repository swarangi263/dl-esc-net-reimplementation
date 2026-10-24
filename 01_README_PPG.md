# ESC-Net: Pseudo Prompt Generator (PPG) + SAM Prompt Encoder

This branch adds **Step 4** of ESC-Net, the Pseudo Prompt Generator
(paper Section 3.3, Figure 3), and **Step 5**, SAM's prompt encoder,
which turns the pseudo prompts into SAM prompt embeddings.

```
image ──► CLIP F_v ─┐
                    ├─► C_v&l ──► PPG ──► points + masks ──► SAM prompt encoder ──► P_sparse, P_dense
names ──► CLIP F_l ─┘   (done)    (new)                       (new)
```

## 1. What was added and why

### New files

| File | What it is | Why |
|---|---|---|
| `models/ppg.py` | `PseudoPromptGenerator`, `batched_kmeans` | Implements Figure 3 (a)→(e): it turns each class's correlation map into up to N_o = 5 pseudo points and masks. |
| `models/sam_prompt.py` | `SAMPromptEncoderBridge`, `load_sam_prompt_encoder_weights` | Embeds PPG output with SAM's **pretrained** prompt encoder, sized for the CLIP feature grid (21×21 or 24×24) instead of SAM's 64×64. |
| `scripts/test_ppg.py` | Synthetic unit test | Checks PPG and bridge logic on a hand-built correlation map whose correct answer is known. It needs no dataset or CLIP. |
| `scripts/test_ppg_pipeline.py` | Real-data integration test | Runs COCO-Stuff val → CLIP → correlation → PPG → prompt encoder. It asserts shapes and finite values, and prints quality diagnostics. |
| `scripts/visualize_ppg.py` | Figure 3 style plot | Shows panels (a)–(e), the pseudo points and the GT for a few classes. This is the main tool for tuning α and the temperature. |
| `jobs/test_ppg.pbs`, `jobs/test_ppg_pipeline.pbs`, `jobs/visualize_ppg.pbs` | PBS jobs | Same template as the existing jobs. |
| `01_README_PPG.md` | This file | |

### Changed files

| File | Change |
|---|---|
| `models/__init__.py` | Exports `PseudoPromptGenerator` and `SAMPromptEncoderBridge`. `segment_anything` is imported lazily inside the bridge, so CLIP-only scripts still run without it. |
| `configs/escnet.yaml` | New `ppg:` keys and a new `sam:` section (see Section 2). |
| `requirements.txt` | Adds `segment-anything` (official GitHub install). |

### How PPG works (`models/ppg.py`)

Input: `C_v&l [B, Nc, H, W]`. All `B × Nc` (image, class) pairs are
processed **in parallel**, as one batch of `M = B·Nc` problems.

| Fig. 3 | Code | Output |
|---|---|---|
| (b) | `probability = softmax(C / temperature, dim=class)` | `[B, Nc, H, W]`: probability that each cell is class n |
| (c) | `foreground = probability > alpha` | `[B, Nc, H, W]` bool |
| (d) | `batched_kmeans` on the (y, x) coordinates of the foreground cells | `cluster_ids [B, Nc, H, W]`, with −1 for background |
| (e) | `region_prob = one_hot(cluster) · foreground · probability` | `masks [B, Nc, K, H, W]` |
| points | Highest-probability cell of each region, converted to input-image pixels | `points [B, Nc, K, 2]` as (x, y), `point_labels [B, Nc, K]` |


### Output shapes (ViT-B/16 @ 336, Nc = 171)

```
C_v&l          [B, 171, 21, 21]
points         [B, 171, 5, 2]        (x, y) in 336-px frame
point_labels   [B, 171, 5]           1 / -1
masks          [B, 171, 5, 21, 21]
P_sparse       [B, 171, 6, 256]
P_dense        [B, 171, 256, 21, 21]
dense_pe       [1, 256, 21, 21]
```

For ViT-L/14 @ 336, replace 21 with 24.

### Known open points for the next step (SAM block)

- **Channel mismatch.** SAM works in 256 dimensions and CLIP `F_v` has
  512 (B/16) or 768 (L/14) channels, so the SAM block needs a
  projection in and out.
- **Only 2 pretrained blocks.** SAM's mask decoder has only **2**
  pretrained two-way transformer blocks, but the paper says it uses 4.
  You'll need to decide how to fill the slots (e.g. reuse the 2 blocks
  twice).
- **Input for ESC-Blocks 2–4.** VLF outputs `[B, Nc, C, H, W]`, so a
  small C → 1 head is needed to give the next PPG a `[B, Nc, H, W]`
  map.

  ---

## 2. Hyperparameters added

All of these are in `configs/escnet.yaml` and are also exposed as
command-line flags on the new scripts.

### `ppg:`

| Key | Default | What it controls | Why this default | Suggested range / when to change |
|---|---|---|---|---|
| `num_objects` (N_o) | **5** | Max pseudo points and masks per class | Given in the paper (Sec. 4.3) | Keep at 5 to match the paper. 1–3 for a cheaper ablation. |
| `softmax_dim` | **`"class"`** | Whether the softmax in Fig. 3 (b) runs over classes per pixel or over pixels per class | Makes α an absolute probability and keeps classes disjoint at α ≥ 0.5 | `"spatial"` only as an ablation. Each class map is then divided by its maximum, so α is relative to the peak (0.5 = half the peak); use a milder temperature, e.g. 0.05. |
| `temperature` | **0.01** | Correlation is divided by it before the softmax | Equal to CLIP's logit scale of 100. Without it the 171-way softmax is almost flat. | 0.01–0.05. **Lower** makes the map sharper (fewer, more confident cells). **Higher** makes it smoother. |
| `alpha` (α) | **0.5** | Threshold for the binary candidate mask, Fig. 3 (c) | The smallest value that guarantees no pixel belongs to two classes | 0.3–0.6. Lower it if too few classes get prompts (low class recall). Raise it if precision or hit rate is low. |
| `kmeans_iters` | **10** | Lloyd iterations of the batched k-means | Converges on a 21×21 grid in a few iterations, and the cost is negligible | 5–20. The result rarely changes beyond 10. |

### `sam:`

| Key | Default | What it controls | Why this default | Suggested range / when to change |
|---|---|---|---|---|
| `model_type` | **`"vit_b"`** | Which SAM checkpoint the prompt-encoder weights come from | The paper doesn't say. The prompt encoder and mask decoder architecture is identical across vit_b, vit_l and vit_h, and vit_b is the smallest download (375 MB). | `vit_l` or `vit_h` only to test whether their decoder weights help. |
| `checkpoint` | `checkpoints/sam_vit_b_01ec64.pth` | Path to the official SAM weights | `checkpoints/` is git-ignored | Must match `model_type`. |
| `embed_dim` | **256** | SAM prompt and token width | Fixed by the pretrained SAM weights | Don't change. |
| `mask_in_chans` | **16** | Hidden width of SAM's mask-downscaling convs | Fixed by the pretrained SAM weights | Don't change. |
| `mask_logit_eps` | **1e-4** | Clamp before `logit()` for mask prompts. Background becomes ≈ −9.2 and confident foreground ≈ +9.2. | Keeps logits in the range SAM saw during training, and avoids ±inf | 1e-4 to 1e-2. A larger eps gives softer mask prompts. |

---