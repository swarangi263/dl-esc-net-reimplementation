# Jobs: Tests and Training

How to run the component tests and train ESC-Net. Environment, datasets and
evaluation are in [`SETUP.md`](SETUP.md); queue limits, logs and service units
in [`SETUP.md` Section 3](SETUP.md#3-running-jobs-on-nscc).

1. [Component tests (interactive)](#1-component-tests-interactive)
2. [PBS jobs](#2-pbs-jobs)
3. [Recommended run order](#3-recommended-run-order)
4. [Training](#4-training)

---

## 1. Component Tests (Interactive)

Before running scripts:

```bash
cd $HOME/scratch/dl-esc-net-reimplementation

module purge
module load miniforge3
conda activate $HOME/scratch/conda_envs/escnet

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

### Inspect COCO-Stuff

```bash
python scripts/inspect_coco.py
```

### Test DataLoader

```bash
python scripts/test_dataloader.py \
    --data-root data/coco_stuff164k \
    --image-size 336 \
    --batch-size 8 \
    --num-workers 4
```

### Test CLIP Text Encoder

```bash
python scripts/test_clip_text.py \
    --model "ViT-B/16" \
    --fine-tune-attention
```

### Test CLIP Spatial Vision Encoder

```bash
python scripts/test_clip_vision.py \
    --data-root data/coco_stuff164k \
    --model "ViT-B/16" \
    --image-size 336 \
    --batch-size 2 \
    --num-workers 2
```

### Test Vision-Language Correlation

```bash
python scripts/test_correlation.py \
    --data-root data/coco_stuff164k \
    --model "ViT-B/16" \
    --image-size 336 \
    --batch-size 2 \
    --num-workers 2
```

### Visualize Correlation Maps

```bash
python scripts/visualize_correlation.py \
    --data-root data/coco_stuff164k \
    --split val \
    --sample-index 0 \
    --model "ViT-B/16" \
    --image-size 336 \
    --max-classes 6 \
    --output-dir outputs/correlation_vis
```

### Test Full ViT-B/16 Pipeline

```bash
python scripts/test_vision_language_pipeline.py \
    --data-root data/coco_stuff164k \
    --model "ViT-B/16" \
    --image-size 336 \
    --batch-size 2 \
    --num-workers 2
```

### Test Full ViT-L/14 Pipeline

```bash
python scripts/test_vision_language_pipeline.py \
    --data-root data/coco_stuff164k \
    --model "ViT-L/14" \
    --image-size 336 \
    --batch-size 1 \
    --num-workers 2
```

### Test PPG + SAM Prompt Encoder

```bash
python scripts/test_ppg.py \
    --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth
```

### Test CLIP → PPG → SAM Prompt Encoder

```bash
python scripts/test_ppg_pipeline.py \
    --data-root data/coco_stuff164k \
    --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth
```

### Visualize PPG

```bash
python scripts/visualize_ppg.py \
    --data-root data/coco_stuff164k \
    --sample-index 0
```

For ViT-L/14, add `--model "ViT-L/14" --batch-size 1`.

### Test SAM Block / VLF / Mask Decoder (synthetic)

```bash
python scripts/test_sam_block.py \
    --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth

python scripts/test_vlf.py

python scripts/test_mask_decoder.py
```

### Test ESC-Net Pipeline Stage by Stage

`--stage sam` stops after the SAM block, `--stage vlf` after VLF,
`--stage full` runs the decoder plus a backward pass and a few
optimizer steps. Details in [`02_README_SAM.md`](02_README_SAM.md),
[`03_README_VLF.md`](03_README_VLF.md), [`04_README_MASK.md`](04_README_MASK.md).

```bash
python scripts/test_escnet_pipeline.py \
    --data-root data/coco_stuff164k \
    --stage full \
    --model "ViT-B/16" \
    --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth \
    --batch-size 1
```

---

## 2. PBS Jobs

The available PBS jobs are:

```text
jobs/
├── test_clip_text.pbs
├── test_clip_vision.pbs
├── test_correlation.pbs
├── visualize_correlation.pbs
├── test_pipeline.pbs
├── test_pipeline_vitl14.pbs
├── test_ppg.pbs
├── test_ppg_pipeline.pbs
├── visualize_ppg.pbs
├── test_sam_block.pbs
├── test_vlf.pbs
├── test_mask_decoder.pbs
├── train.pbs
├── evaluate.pbs
└── prepare_eval_data.pbs
```

`train.pbs` is described in Section 4; `evaluate.pbs` and
`prepare_eval_data.pbs` in [`SETUP.md`](SETUP.md) Sections 6 and 5.3.

Submit the jobs from the project root:

```bash
cd $HOME/scratch/dl-esc-net-reimplementation
```

| Test | Command |
|---|---|
| CLIP text | `qsub jobs/test_clip_text.pbs` |
| CLIP vision | `qsub jobs/test_clip_vision.pbs` |
| Correlation | `qsub jobs/test_correlation.pbs` |
| Correlation visualization | `qsub jobs/visualize_correlation.pbs` |
| Full ViT-B/16 pipeline | `qsub jobs/test_pipeline.pbs` |
| Full ViT-L/14 pipeline | `qsub jobs/test_pipeline_vitl14.pbs` |
| PPG | `qsub jobs/test_ppg.pbs` |
| PPG pipeline | `qsub jobs/test_ppg_pipeline.pbs` |
| PPG visualization (images in `outputs/ppg_vis/`) | `qsub jobs/visualize_ppg.pbs` |
| SAM block (unit test + pipeline up to SAM block) | `qsub jobs/test_sam_block.pbs` |
| VLF (unit test + pipeline up to VLF) | `qsub jobs/test_vlf.pbs` |
| Mask decoder (unit test + full model forward/backward) | `qsub jobs/test_mask_decoder.pbs` |

Logs go to `logs/`, one file per job named by job ID. Check submitted
jobs with `qstat -u $USER`.

---

## 3. Recommended Run Order

```text
1. test_dataloader.py
2. test_clip_text.pbs
3. test_clip_vision.pbs
4. test_correlation.pbs
5. visualize_correlation.pbs
6. test_pipeline.pbs
7. test_pipeline_vitl14.pbs
8. test_ppg.pbs
9. test_ppg_pipeline.pbs
10. visualize_ppg.pbs
11. test_sam_block.pbs
12. test_vlf.pbs
13. test_mask_decoder.pbs
14. train.pbs     (short test run, Section 4.2)
15. evaluate.pbs  (SETUP.md Section 6)
16. prepare_eval_data.pbs, then evaluate.pbs on the zero-shot benchmarks (SETUP.md Sections 5–6)
```

---

## 4. Training

`train.py` trains ESC-Net on COCO-Stuff train2017 (171 classes) on a
single GPU. The training setup is listed in the
[README](../README.md#training-setup). `--model`, `--iterations` and
`--batch-size` override the config for a single run.

Output in `runs/<OUTPUT_DIR>/`:

- `last.pth`: written every 2,000 iterations and at the end. If it
  exists when the job starts, training **resumes** from it.
- `best.pth`: the checkpoint with the best COCO-Stuff val mIoU so far.
  Val mIoU is measured on the first 500 val images every 5,000
  iterations and at the last iteration.

Both files store the config they were trained with, so evaluation
always rebuilds the matching model.

### 4.1 Short test run

Before the full run, check that training works end to end. The
default job trains ViT-B/16 for 500 iterations (about 2,000 images),
then evaluates on 500 val images:

```bash
cd $HOME/scratch/dl-esc-net-reimplementation
git pull
mkdir -p logs
qsub jobs/train.pbs
```

A healthy training log shows:

```text
[COCOStuffDataset] Found 118287 samples.
Training ViT-B/16 for 500 iterations, batch 4, bf16=False
iter     50/500 | loss ... | lr ... | ... s/it | mem ... GB
...
iter    500 | COCO-Stuff val mIoU (500 images): ...
Done. Best COCO-Stuff val mIoU: ...
```

The loss should fall clearly. mIoU after 500 iterations is low; this
run only checks the pipeline. Note `s/it` and `mem` (peak GPU memory)
to plan the full run.

### 4.2 Full training run

```bash
qsub -l walltime=24:00:00 \
     -v MODEL=ViT-L/14,ITERATIONS=80000,OUTPUT_DIR=runs/vitl14 \
     jobs/train.pbs
```

- **Time:** ViT-L/14, 80k iterations, batch 4 takes about 70 h on one
  A100 40 GB.
- **Walltime:** if the job is stopped by its time limit, submit the
  **same command** again. It resumes from `runs/vitl14/last.pth`
  (at most 2,000 iterations are repeated).
- **Out of memory:** the paper used 4 GPUs (batch 4 in total). On one
  GPU, keep `esc.class_chunk_size: 16` and `esc.checkpoint_chunks: true`
  (the config defaults; slower, same results). If that is not enough,
  add `--batch-size 2` to the `python -u train.py` command in
  `jobs/train.pbs` (this changes the training setup).
- **Collapse:** a loss stuck at about 0.036 means the model predicts
  every class with probability 1/171 everywhere. Val mIoU then drops
  towards 0; stop the run.
- **Disk space:** each checkpoint is several GB. Only `last.pth` and
  `best.pth` are kept per run.
