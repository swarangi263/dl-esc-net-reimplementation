# ESC-Net: Pseudo Prompt Generator (PPG) + SAM Prompt Encoder

The Pseudo Prompt Generator (paper Section 3.3, Figure 3) turns each
class's correlation map into pseudo points and masks; SAM's prompt
encoder turns those into prompt embeddings for the SAM block
([`02_README_SAM.md`](02_README_SAM.md)).

```
image ──► CLIP F_v ─┐
                    ├─► C_v&l ──► PPG ──► points + masks ──► SAM prompt encoder ──► P_sparse, P_dense
names ──► CLIP F_l ─┘
```

## 1. Code

| File | What it is |
|---|---|
| `models/ppg.py` | `PseudoPromptGenerator`, `batched_kmeans`: Figure 3 (a)→(e), up to N_o = 5 points and masks per class. |
| `models/sam_prompt.py` | `SAMPromptEncoderBridge`: SAM's **pretrained** prompt encoder, sized for the CLIP feature grid (21×21 or 24×24) instead of SAM's 64×64. `segment_anything` is imported lazily, so CLIP-only scripts run without it. |
| `scripts/visualize_ppg.py`, `jobs/visualize_ppg.pbs` | Figure 3 style plot: panels (a)–(e), pseudo points and GT for a few classes. |
| `scripts/smoke_test.py` | Checks PPG on a hand-built correlation map with a known answer (absent class, flat image, small class, two separate blobs) and the prompt-encoder shapes. |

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

---

## 2. Settings

All of these are in `configs/escnet.yaml`. The softmax in Fig. 3 (b)
runs over the classes at each pixel (a softmax over pixels per class
was ablation J and run 2; no gain, removed).

### `ppg:`

| Key | Default | What it controls | Why this default | Suggested range / when to change |
|---|---|---|---|---|
| `num_objects` (N_o) | **5** | Max pseudo points and masks per class | Given in the paper (Sec. 4.3) | Keep at 5 to match the paper. 1–3 for a cheaper ablation. |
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