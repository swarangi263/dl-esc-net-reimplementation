# ESC-Net Reimplementation
---

## 1. NSCC Environment Setup

Go to the project directory:

```bash
cd $HOME/scratch/dl-esc-net-reimplementation
```

Load Miniforge and activate the ESC-Net environment:

```bash
module purge
module load miniforge3

conda activate $HOME/scratch/conda_envs/escnet
```

Add the project root to `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

The tested environment is:

```text
PyTorch: 2.11.0+cu128
CUDA:   12.8
GPU:    NVIDIA A100-SXM4-40GB
```

Check the environment:

```bash
python - <<'PY'
import torch
import clip

print("Torch:", torch.__version__)
print("Torch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("CLIP import: OK")
print("ViT-B/16 available:", "ViT-B/16" in clip.available_models())
print("ViT-L/14 available:", "ViT-L/14" in clip.available_models())
PY
```

---

## 2. Install Dependencies

The project dependencies are listed in:

```text
requirements.txt
```

Activate the environment first:

```bash
module purge
module load miniforge3
conda activate $HOME/scratch/conda_envs/escnet
```

Then install the dependencies:

```bash
pip install -r requirements.txt
```

The current requirements include:

```text
torch==2.11.0+cu128
torchvision==0.26.0+cu128
OpenAI CLIP
numpy
Pillow
matplotlib
PyYAML
tqdm
```

If PyTorch needs to be reinstalled separately with CUDA 12.8:

```bash
python -m pip uninstall -y torch torchvision

python -m pip install \
torch==2.11.0 \
torchvision==0.26.0 \
--index-url https://download.pytorch.org/whl/cu128
```
Install SAM and download the ViT-B checkpoint (used by the PPG scripts):

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git

mkdir -p checkpoints
wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```


---

## 3. Download COCO-Stuff 164K

Create the data directory:

```bash
cd $HOME/scratch/dl-esc-net-reimplementation

mkdir -p data/coco_stuff164k
cd data/coco_stuff164k
```

Download COCO 2017 train images:

```bash
wget \
http://images.cocodataset.org/zips/train2017.zip
```

Download COCO 2017 validation images:

```bash
wget \
http://images.cocodataset.org/zips/val2017.zip
```

Download COCO-Stuff semantic annotations:

```bash
wget \
http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip
```

Verify the archives:

```bash
unzip -t train2017.zip

unzip -t val2017.zip

unzip -t stuffthingmaps_trainval2017.zip
```

Extract the image archives:

```bash
mkdir -p images
mkdir -p annotations

unzip -nq train2017.zip -d images

unzip -nq val2017.zip -d images
```

Extract the semantic masks:

```bash
unzip -nq \
stuffthingmaps_trainval2017.zip \
-d annotations
```

Expected layout:

```text
data/coco_stuff164k/
├── images/
│   ├── train2017/
│   └── val2017/
└── annotations/
    ├── train2017/
    └── val2017/
```

Check the sample counts:

```bash
find images/train2017 -name "*.jpg" | wc -l

find images/val2017 -name "*.jpg" | wc -l

find annotations/train2017 -name "*.png" | wc -l

find annotations/val2017 -name "*.png" | wc -l
```

Expected:

```text
118287
5000
118287
5000
```

---

## 4. Scripts

The main scripts are:

```text
scripts/
├── inspect_coco.py
├── test_dataloader.py
├── test_clip_text.py
├── test_clip_vision.py
├── test_correlation.py
├── visualize_correlation.py
└── test_vision_language_pipeline.py
```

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
optimizer steps. Details in `02_README_SAM.md`, `03_README_VLF.md`,
`04_README_MASK.md`.

```bash
python scripts/test_escnet_pipeline.py \
    --data-root data/coco_stuff164k \
    --stage full \
    --model "ViT-B/16" \
    --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth \
    --batch-size 1
```


---

## 5. PBS Jobs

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
└── evaluate.pbs
```

`train.pbs` and `evaluate.pbs` are described in Section 7.

Submit the jobs from the project root:

```bash
cd $HOME/scratch/dl-esc-net-reimplementation
```

### CLIP Text Test

```bash
qsub jobs/test_clip_text.pbs
```

### CLIP Vision Test

```bash
qsub jobs/test_clip_vision.pbs
```

### Correlation Test

```bash
qsub jobs/test_correlation.pbs
```

### Correlation Visualization

```bash
qsub jobs/visualize_correlation.pbs
```

### Full ViT-B/16 Pipeline

```bash
qsub jobs/test_pipeline.pbs
```

### Full ViT-L/14 Pipeline

```bash
qsub jobs/test_pipeline_vitl14.pbs
```

### PPG Test

```bash
qsub jobs/test_ppg.pbs
```

### PPG Pipeline

```bash
qsub jobs/test_ppg_pipeline.pbs
```

### PPG Visualization

```bash
qsub jobs/visualize_ppg.pbs
```

Logs go to `logs/`, one file per job named by job ID. Images go to `outputs/ppg_vis/`.

### SAM Block (unit test + pipeline up to SAM block)

```bash
qsub jobs/test_sam_block.pbs
```

### VLF (unit test + pipeline up to VLF)

```bash
qsub jobs/test_vlf.pbs
```

### Mask Decoder (unit test + full model forward/backward)

```bash
qsub jobs/test_mask_decoder.pbs
```

Logs go to `logs/`, one file per job named by job ID.

Check submitted jobs:

```bash
qstat -u $USER
```

---

## 6. Recommended Run Order

Run the tests in this order:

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
14. train.pbs     (short test run, Section 7.2)
15. evaluate.pbs  (Section 7.5)
```

---

## 7. Training and Evaluation

### 7.1 What `train.py` does

Trains ESC-Net on COCO-Stuff train2017 (171 classes) on a single GPU.

| Setting | Value | Source |
|---|---|---|
| Input size | 336 × 336 | paper, Sec. 4.3 |
| Optimizer | AdamW, lr 2e-6 (CLIP + SAM), 2e-4 (rest) | paper, Sec. 4.3 |
| Weight decay | 1e-4 | not in paper (CAT-Seg) |
| Iterations / batch size | 80,000 / 4 | not in paper (CAT-Seg) |
| Learning-rate schedule | cosine decay to 0 | not in paper (CAT-Seg) |
| Loss | per-pixel binary cross-entropy over the classes, label 255 ignored | not in paper (CAT-Seg) |
| Mixed precision | bf16 (`train.amp_bf16: true`) | not in paper |

All values are in the `optimizer:` and `train:` sections of
`configs/escnet.yaml`. `--model`, `--iterations` and `--batch-size`
override the config for a single run.

Output in `runs/<OUTPUT_DIR>/`:

- `last.pth`: written every 2,000 iterations and at the end. If it
  exists when the job starts, training **resumes** from it.
- `best.pth`: the checkpoint with the best COCO-Stuff val mIoU so far.
  Val mIoU is measured on the first 500 val images every 5,000
  iterations and at the last iteration.

Both files store the config they were trained with, so evaluation
always rebuilds the matching model.

### 7.2 Short test run

Before the full run, check that training works end to end. The
default job trains ViT-B/16 for 500 iterations (about 2,000 images),
then evaluates on 500 val images:

```bash
cd $HOME/dl-esc-net-reimplementation    # project root
git pull
mkdir -p logs
qsub jobs/train.pbs
```

`qsub` prints the job ID, e.g. `25878978.pbs101`.

The job files use `$HOME/scratch/dl-esc-net-reimplementation` and
`$HOME/scratch/conda_envs/escnet`. If the project and environment live
in your home folder instead, link them once (the links take no space):

```bash
mkdir -p $HOME/scratch/conda_envs
ln -s $HOME/dl-esc-net-reimplementation $HOME/scratch/dl-esc-net-reimplementation
ln -s $HOME/conda_envs/escnet $HOME/scratch/conda_envs/escnet
```

### 7.3 Monitoring a job

```bash
qstat -u $USER                            # Q = queued, R = running
qstat -f <job ID> | grep -i comment       # why a queued job is waiting
tail -f logs/<job ID>*                    # live log (Ctrl+C stops viewing only)
```

- **Queue:** jobs are submitted to `normal`, which only routes them.
  PBS moves them to a GPU queue (e.g. `gdev` for short jobs). A
  comment like `would exceed overall limit on resource ngpus` means
  that queue's GPUs are all in use; the job starts by itself later.
- **Logs:** every job writes its own file to `logs/`, named by job ID.
  `train.pbs` and `evaluate.pbs` write it while the job runs
  (`#PBS -k oed`); other jobs write it when they end.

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
run only checks the pipeline. Note `s/it` (80,000 iterations take
about 22 hours at 1 s/it) and `mem` (peak GPU memory) to plan the full
run.

### 7.4 Full training run

```bash
qsub -l walltime=24:00:00 \
     -v MODEL=ViT-L/14,ITERATIONS=80000,OUTPUT_DIR=runs/vitl14 \
     jobs/train.pbs
```

- **Walltime:** if the job is stopped by its time limit, submit the
  **same command** again. It resumes from `runs/vitl14/last.pth`
  (at most 2,000 iterations are repeated).
- **Out of memory:** the paper used 4 GPUs (batch 4 in total). On one
  GPU, keep `esc.checkpoint_chunks: true` and set
  `esc.class_chunk_size: 16` first (slower, same results); if that is
  not enough, add
  `--batch-size 2` to the `python -u train.py` command in
  `jobs/train.pbs` (this changes the training setup).
- **Disk space:** each checkpoint is several GB. Only `last.pth` and
  `best.pth` are kept per run.

### 7.5 Evaluation

`evaluate.py` measures mIoU (paper Sec. 4.2): each image is fed at
336 × 336, the prediction is resized to the original label size, and
one confusion matrix is accumulated over the whole dataset (label 255
ignored). It prints the IoU of every class and the mIoU.

```bash
qsub jobs/evaluate.pbs                                                     # runs/test_vitb16/best.pth, all 5,000 val images
qsub -v CHECKPOINT=runs/vitl14/best.pth jobs/evaluate.pbs                  # full run
qsub -v CHECKPOINT=runs/test_vitb16/best.pth,MAX_IMAGES=200 jobs/evaluate.pbs   # quick check
```

Currently only COCO-Stuff val2017 is supported. The paper's zero-shot
benchmarks (ADE20K A-150 / A-847, PASCAL-Context PC-59 / PC-459,
PASCAL-VOC PAS-20) still need dataset loaders and class lists.
