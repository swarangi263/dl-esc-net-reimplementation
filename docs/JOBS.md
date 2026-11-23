# Jobs: Smoke Test, Diagnostics and Training

How to check the code, run the diagnostics and train ESC-Net.
Environment, datasets and evaluation are in [`SETUP.md`](SETUP.md);
queue limits, logs and service units in
[`SETUP.md` Section 3](SETUP.md#3-running-jobs-on-nscc).

1. [Smoke test](#1-smoke-test)
2. [Diagnostics and visualisations](#2-diagnostics-and-visualisations)
3. [PBS jobs](#3-pbs-jobs)
4. [Training](#4-training)

---

## 1. Smoke Test

`scripts/smoke_test.py` checks the code after a change, before a long
training job:

- **unit checks** on synthetic tensors (CPU or GPU, no CLIP or data):
  PPG prompts, SAM prompt encoder and block, VLF, mask decoder, and
  that class chunking and gradient checkpointing do not change outputs
  or gradients;
- **`--full`** (GPU): builds the model from a config and checks that
  the SAM weights load, the correlation heads start at zero, the
  output shapes, a finite training loss, gradients in both learning-rate
  groups and `predict()`; with `--data-root` also one real batch.

```bash
qsub jobs/smoke_test.pbs                                    # ViT-B/16, configs/escnet.yaml
qsub -v MODEL=ViT-L/14@336px jobs/smoke_test.pbs            # run 7 as trained
```

Interactively, from the project root:

```bash
module purge
module load miniforge3
conda activate $HOME/scratch/conda_envs/escnet
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

python scripts/smoke_test.py                                # unit checks only
python scripts/smoke_test.py --full --model ViT-B/16 \
    --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth \
    --data-root data/coco_stuff164k
```

The log ends with `SMOKE TEST: PASS`; the first failed check stops it
with `FAIL: <check>`.

---

## 2. Diagnostics and Visualisations

| Script | Job | What it does |
|---|---|---|
| `scripts/visualize_correlation.py` | `visualize_correlation.pbs` | CLIP correlation maps of one image |
| `scripts/visualize_ppg.py` | `visualize_ppg.pbs` | PPG stages (Fig. 3) of one image, in `outputs/ppg_vis/` |
| `scripts/eval_clip_correlation.py` | `eval_clip_correlation.pbs` | zero-shot mIoU of the CLIP correlation alone (argmax of C_v&l), original vs fine-tuned CLIP |

```bash
qsub jobs/visualize_correlation.pbs
qsub jobs/visualize_ppg.pbs
qsub -v CHECKPOINT=<run>/best.pth,BENCHMARK=a150 jobs/eval_clip_correlation.pbs
```

---

## 3. PBS Jobs

```text
jobs/
├── smoke_test.pbs              Section 1
├── visualize_correlation.pbs   Section 2
├── visualize_ppg.pbs           Section 2
├── eval_clip_correlation.pbs   Section 2
├── train.pbs                   Section 4
├── evaluate.pbs                SETUP.md Section 6
├── extract_coco.pbs            SETUP.md Section 4 (one-time data setup)
├── extract_annotations.pbs     SETUP.md Section 4 (one-time data setup)
└── prepare_eval_data.pbs       SETUP.md Section 5.3 (one-time data setup)
```

Submit from the project root (`$HOME/scratch/dl-esc-net-reimplementation`).
Logs go to `logs/`, one file per job named by job ID; `qstat -u $USER`
lists your jobs.

Order for a fresh setup: data (SETUP.md Sections 4–5), `smoke_test.pbs`,
a short `train.pbs` run (Section 4.1), the full run, then `evaluate.pbs`.

---

## 4. Training

`train.py` trains ESC-Net on COCO-Stuff train2017 (171 classes) on a
single GPU. The training setup is listed in the
[README](../README.md#training-setup). `--model`, `--iterations` and
`--batch-size` override the config for a single run.

Output in `OUTPUT_DIR`:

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
qsub -q glong -l walltime=80:00:00 \
     -v MODEL=ViT-L/14@336px,ITERATIONS=80000,CONFIG=configs/escnet.yaml,OUTPUT_DIR=$HOME/scratch/escnet_runs/<name> \
     jobs/train.pbs
```

`CONFIG` selects the config: `configs/escnet.yaml` is run 7, the final
model. For run 6, copy it and set `data.augment: false` and
`sam_block.per_class_vlf: false` (see [`RESULTS.md`](RESULTS.md)). `MODEL` overrides `clip.backbone` and
defaults to ViT-B/16 (the short test run), so always set it for a full
run.

- **Time:** ViT-L/14@336px, 80k iterations, batch 4 takes about 46 h on
  one A100 40 GB (run 7: 1.99 s/it, 17.1 GB; run 6: 1.88 s/it).
- **Walltime:** if the job is stopped by its time limit, submit the
  **same command** again. It resumes from `<OUTPUT_DIR>/last.pth`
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
