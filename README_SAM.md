# ESC-Net: SAM Block (paper Section 3.4)

Branch: `anan-ppg`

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

Related READMEs: `README_PPG.md` (Section 3.3), `README_VLF.md`
(Section 3.5) and `README_MASK.md` (Section 3.6 and the full model).

---

## 1. What was added and why

### Files

| File | What | Why |
|---|---|---|
| `models/sam_block.py` | `SAMBlock` | Section 3.4 / Eq. (2): prompt self-attention, then bidirectional cross-attention, then 1×1 conv fusion |
| `models/sam_prompt.py` (changed) | `load_sam_checkpoint`, `load_sam_submodule_weights`; the bridge now also accepts an already-loaded state dict | The SAM checkpoint (~375 MB) is read **once** and shared by the prompt encoder and all 4 SAM blocks |
| `models/escnet.py` | `ESCNet.esc_block(..., stop_after_sam=True)` | Runs one ESC block up to the SAM block, so this stage can be tested on its own |
| `scripts/test_sam_block.py` | Synthetic unit test | Checks shapes, weight loading, Eq. (2), class-order invariance, any Nc and gradients |
| `scripts/test_escnet_pipeline.py --stage sam` | Real-data test | COCO-Stuff → CLIP → C_v&l → PPG → prompt encoder → SAM block, for all 4 blocks |
| `jobs/test_sam_block.pbs` | PBS job | Runs both tests above |
| `configs/escnet.yaml` (changed) | `sam_block:` section | See Section 2 |

### How it works

For every image b and class n (all B·Nc pairs batched together):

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
   of class order, which `test_sam_block.py` checks.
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
- **Pretrained or random.** `sam_block.pretrained: false` (or
  `--sam-rand-init`) builds the "rand init" ablation of Table 2 (b).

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
| `sam.model_type` / `sam.checkpoint` | vit_b, `sam_vit_b_01ec64.pth` | not in paper | The decoder architecture is identical for vit_b, l and h; vit_b is the smallest download | vit_b. Try vit_l or vit_h only to compare decoder weights. |
| lr for SAM two-way blocks + prompt encoder | **2e-6** | paper, Sec. 4.3 | "CLIP encoder and SAM blocks … 2×10⁻⁶" | 2e-6 |
| lr for `proj_in`, fusion conv | **2e-4** | paper, Sec. 4.3 | "the rest of the model … 2×10⁻⁴" | 2e-4 |
| Optimizer | **AdamW** | paper, Sec. 4.3 | — | AdamW |

The PPG and prompt-encoder settings (`ppg.*`, `sam.mask_logit_eps`)
are documented in `README_PPG.md`.

---

## 3. How to run up to the SAM block (nothing after it) and verify it

Everything runs on the remote GPU server. On the laptop, the code was
only syntax-checked; it was never executed.

### 3.1 Prerequisites

1. **Get the code onto the server.** The branch `anan-ppg` is local
   only, so push it or copy the files over (see `README_PPG.md` §3.1).
2. **Check the environment.** You need the existing environment plus
   `segment_anything` and `checkpoints/sam_vit_b_01ec64.pth` (setup in
   `README_PPG.md` §3.2).
3. **Run the earlier tests first.** These should already pass:
   - the CLIP tests from `README.md`
   - `scripts/test_ppg.py`
   - `scripts/test_ppg_pipeline.py`
4. **Check the job paths.** The PBS jobs use the same hard-coded
   `PROJECT_ROOT`, conda env and log paths as the existing jobs. Edit
   them if your checkout lives elsewhere.

```bash
cd /home/users/ntu/tejasvit/scratch/dl-esc-net-reimplementation
module purge
module load miniforge3
conda activate /home/users/ntu/tejasvit/scratch/conda_envs/escnet
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

### 3.2 Run

You can run the whole stage with one job:

```bash
qsub jobs/test_sam_block.pbs
```

The log goes to `logs/test_sam_block.log`. Or run the two steps
interactively.

Step 1, the synthetic unit test. It needs no dataset or CLIP, and runs
on GPU or CPU:

```bash
python scripts/test_sam_block.py --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth
```

Step 2, real data up to the SAM block of all 4 ESC blocks (no VLF, no
decoder):

```bash
python scripts/test_escnet_pipeline.py --data-root data/coco_stuff164k --stage sam --model "ViT-B/16" --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth --batch-size 2
```

For ViT-L/14 (the config default), drop `--model` and use
`--batch-size 1`.

### 3.3 What "working" looks like

**Step 1** must end with `SAM BLOCK UNIT TEST: PASS`. Key lines:

```
  [ok] SAM layer 0: loaded 36/36 tensors (strict)
  [ok] SAM layer 0: weights equal checkpoint tensors
  [ok] SAM layer 1: loaded 36/36 tensors (strict)
  [ok] Eq. (2): Conv(mean_n F^n) == mean_n Conv(F^n) (tied weights)
  [ok] output independent of class order
  [ok] works with Nc = 1 / 2 / 4
  [ok] different prompts -> different per-class refined features
  [ok] gradients reach proj_in, SAM two-way block and fusion conv
  [ok] ViT-L/14 sizes: F'_v (1, 768, 24, 24)
```

**Step 2** must end with `ESC-NET PIPELINE (SAM): PASS`. Check the
following:

- **Weight loading:** `SAM prompt encoder: loaded 17/17` and, for each
  of the 4 SAM blocks, `loaded 36/36`, with blocks 1–4 coming from SAM
  layers 0, 1, 0, 1.
- **Shapes,** for every ESC block:
  `PPG points (2, 171, 5, 2)`, `P_sparse (2, 171, 6, 256)`,
  `P_dense (2, 171, 256, 21, 21)` and
  `F'_v (SAM block) (2, 512, 21, 21)`.
- **`||F_v - F_v_prev|| / ||F_v||`** is finite and greater than 0, so
  the block changes the features. Before training, `proj_in` and the
  fusion conv are random, so the value can be large (order 1). That's
  expected and says nothing about quality yet.
- **`prompted classes / image`** matches what `test_ppg_pipeline.py`
  reported for the same images. In this stage every block reads the
  same C_v&l, because there's no VLF to refine it.

### 3.4 What this does *not* verify

- **Whether pretrained SAM really helps.** That only shows after
  training: Table 2 (b) vs. (c). Rerun with `--sam-rand-init` to
  confirm the pipeline also works for that ablation.
- **The VLF, decoder and training.** See `README_VLF.md` and
  `README_MASK.md`.
