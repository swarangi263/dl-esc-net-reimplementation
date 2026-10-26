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

## 1. What was added and why

### Files

| File | What | Why |
|---|---|---|
| `models/sam_block.py` | `SAMBlock` | Section 3.4 / Eq. (2): prompt self-attention, then bidirectional cross-attention, then 1×1 conv fusion |
| `models/sam_prompt.py` (changed) | `load_sam_checkpoint`, `load_sam_submodule_weights`; the bridge now also accepts an already-loaded state dict | The SAM checkpoint (~375 MB) is read **once** and shared by the prompt encoder and all 4 SAM blocks |
| `models/escnet.py` | `ESCNet.esc_block(..., stop_after_sam=True)` | Runs one ESC block up to the SAM block, so this stage can be tested on its own |
| `models/sam_block.py` (changed) | Class chunking, gradient checkpointing, input checks | Fit large class counts in memory and catch mismatched inputs early; see "Memory" and "Input checks" below |
| `scripts/test_sam_block.py` | Synthetic unit test | Checks shapes, weight loading, Eq. (2), class-order invariance, any Nc, chunking / checkpointing, input checks and gradients |
| `scripts/test_escnet_pipeline.py --stage sam` | Real-data test | COCO-Stuff → CLIP → C_v&l → PPG → prompt encoder → SAM block, for all 4 blocks |
| `jobs/test_sam_block.pbs` | PBS job | Runs both tests above |
| `configs/escnet.yaml` (changed) | `sam_block:` section; `esc.class_chunk_size`, `esc.checkpoint_chunks` | See Section 2 |
| `requirements.txt` (changed) | CLIP line is now `git+https://github.com/openai/CLIP.git` | The old `OpenAI CLIP` line is not valid for pip |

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

### Memory: class chunking and gradient checkpointing

The two-way block runs on B·Nc copies of the feature map. That is
171 copies per image in training and 847 or 459 at test time
(A-847, PC-459), too many for one attention call. Two options reduce
memory. **Neither changes the output**; `test_sam_block.py` checks
this.

- **`class_chunk_size`** (config: `null`; e.g. 16 when memory is
  short): with 16, the block processes 16 classes at a time. The class mean of Eq. (2) is a **running sum**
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
| `esc.class_chunk_size` | **null** (all classes at once) | not in paper | Memory only; bounds how many classes go through one call. Shared with the VLF blocks and the decoder. | null for speed. Set e.g. 16 if you run out of memory (A-847 / PC-459 eval, ViT-L/14 training). |
| `esc.checkpoint_chunks` | **true** | not in paper | Memory only; recompute chunks in the backward pass (training only). Shared with the VLF blocks and the decoder. | true. Without it, ViT-B/16 batch 4 runs out of memory on a 40 GB A100. |
| `sam.model_type` / `sam.checkpoint` | vit_b, `sam_vit_b_01ec64.pth` | not in paper | The decoder architecture is identical for vit_b, l and h; vit_b is the smallest download | vit_b. Try vit_l or vit_h only to compare decoder weights. |
| lr for SAM two-way blocks + prompt encoder | **2e-6** | paper, Sec. 4.3 | "CLIP encoder and SAM blocks … 2×10⁻⁶" | 2e-6 |
| lr for `proj_in`, fusion conv | **2e-4** | paper, Sec. 4.3 | "the rest of the model … 2×10⁻⁴" | 2e-4 |
| Optimizer | **AdamW** | paper, Sec. 4.3 | — | AdamW |

The PPG and prompt-encoder settings (`ppg.*`, `sam.mask_logit_eps`)
are documented in `01_README_PPG.md`.

---

## 3. How to run up to the SAM block (nothing after it) and verify it

Everything runs on the remote GPU server. On the laptop, the code was
only syntax-checked; it was never executed.

### 3.1 Prerequisites

1. **Get the code onto the server.** Push your branch, then on the
   server run `git fetch` and check it out (or `git pull` if it is
   already checked out).
2. **Check the environment.** You need the existing environment plus
   `segment_anything` and the SAM ViT-B checkpoint. With the
   environment activated (commands below):

   ```bash
   pip install -r requirements.txt
   mkdir -p checkpoints
   wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
   ```
3. **Run the earlier tests first.** These should already pass:
   - the CLIP tests from `README.md`
   - `scripts/test_ppg.py`
   - `scripts/test_ppg_pipeline.py`
4. **Check the job paths.** The PBS jobs use the same hard-coded
   `PROJECT_ROOT`, conda env and log paths as the existing jobs. Edit
   them if your checkout lives elsewhere.

```bash
cd $HOME/scratch/dl-esc-net-reimplementation
module purge
module load miniforge3
conda activate $HOME/scratch/conda_envs/escnet
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

### 3.2 Run

You can run the whole stage with one job:

```bash
qsub jobs/test_sam_block.pbs
```

The log goes to `logs/`, named by job ID (see `qstat -u $USER`).
Or run the two steps interactively.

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
  [ok] class_chunk_size = 1 / 3 / None: same F'_v and per-class maps
  [ok] checkpoint_chunks: same gradients as without checkpointing
  [ok] rejects sparse prompts with wrong batch size
  [ok] rejects dense prompts with wrong class count
  [ok] rejects dense_pe on the wrong grid
  [ok] rejects integer F_v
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
- **The VLF, decoder and training.** See `03_README_VLF.md` and
  `04_README_MASK.md`.
