# Setup: Cluster, Datasets, Evaluation

How to set up the NSCC environment, download and prepare the training and
evaluation datasets, and evaluate a trained ESC-Net checkpoint. Training
and the component tests are described in [`JOBS.md`](JOBS.md).

1. [NSCC environment](#1-nscc-environment)
2. [Dependencies](#2-dependencies)
3. [Running jobs on NSCC](#3-running-jobs-on-nscc)
4. [Training data: COCO-Stuff 164K](#4-training-data-coco-stuff-164k)
5. [Evaluation data: zero-shot benchmarks](#5-evaluation-data-zero-shot-benchmarks)
6. [Evaluation](#6-evaluation)

---

## 1. NSCC Environment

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

The job files (`jobs/*.pbs`) use `$HOME/scratch/dl-esc-net-reimplementation`
and `$HOME/scratch/conda_envs/escnet`. If the project and environment live in
your home folder instead, link them once (the links take no space):

```bash
mkdir -p $HOME/scratch/conda_envs
ln -s $HOME/dl-esc-net-reimplementation $HOME/scratch/dl-esc-net-reimplementation
ln -s $HOME/conda_envs/escnet $HOME/scratch/conda_envs/escnet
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

## 2. Dependencies

Activate the environment first (Section 1), then install the dependencies
from `requirements.txt`:

```bash
pip install -r requirements.txt
```

`requirements.txt` contains:

```text
torch==2.11.0+cu128
torchvision==0.26.0+cu128
git+https://github.com/openai/CLIP.git
git+https://github.com/facebookresearch/segment-anything.git
numpy
Pillow
matplotlib
PyYAML
scipy          # reads the PASCAL-Context .mat files (Section 5.3)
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

Download the SAM ViT-B checkpoint (ESC-Net initialises its SAM blocks from
it):

```bash
mkdir -p checkpoints
wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

---

## 3. Running Jobs on NSCC

Submit jobs from the project root. `qsub` prints the job ID, e.g.
`25878978.pbs101`.

```bash
qstat -u $USER                            # Q = queued, R = running
qstat -f <job ID> | grep -i comment       # why a queued job is waiting
qstat -xf <job ID> | grep Exit_status     # finished job: 0 = success
tail -f logs/<job ID>*                    # live log (Ctrl+C stops viewing only)
```

- **Queues:** jobs are submitted to `normal`, which only routes them by
  walltime to a GPU queue (e.g. `gdev` for short jobs, `glong` for long
  ones). Each queue limits how many jobs one user can run at once
  (`qstat -Qf <queue> | grep max_run`).
- **Waiting jobs:** a comment like `would exceed overall limit on
  resource ngpus` means all GPUs in that queue are busy; the job starts by
  itself later. Don't cancel and resubmit: a queued job keeps its place.
- **Logs:** every job writes its own file to `logs/`, named by job ID.
  `train.pbs` and `evaluate.pbs` write it while the job runs
  (`#PBS -k oed`); other jobs write it when they end.
- **Service units (SU):** a GPU job costs 64 SU per GPU-hour on ASPIRE 2A.
  `myprojects` shows the grant, the balance and the SU held for running
  jobs ("In Doubt"). A queued or running job reserves its full requested
  walltime; unused time is returned when it ends.

---

## 4. Training Data: COCO-Stuff 164K

Create the data directory:

```bash
cd $HOME/scratch/dl-esc-net-reimplementation

mkdir -p data/coco_stuff164k
cd data/coco_stuff164k
```

Download the COCO 2017 train and validation images and the COCO-Stuff
semantic annotations:

```bash
wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip
wget http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip
```

Verify the archives:

```bash
unzip -t train2017.zip
unzip -t val2017.zip
unzip -t stuffthingmaps_trainval2017.zip
```

Extract the images and the semantic masks:

```bash
mkdir -p images
mkdir -p annotations

unzip -nq train2017.zip -d images
unzip -nq val2017.zip -d images

unzip -nq stuffthingmaps_trainval2017.zip -d annotations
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
find images/train2017 -name "*.jpg" | wc -l       # 118287
find images/val2017 -name "*.jpg" | wc -l         # 5000
find annotations/train2017 -name "*.png" | wc -l  # 118287
find annotations/val2017 -name "*.png" | wc -l    # 5000
```

Check that no file was left empty, e.g. by an interrupted extraction or a
full disk quota. Training crashes when it reaches an empty file:

```bash
find images annotations -size 0      # should print nothing
```

Re-extract any file it lists, or download a single image directly:

```bash
wget -O images/train2017/<name>.jpg http://images.cocodataset.org/train2017/<name>.jpg
```

Keep the zip files until the counts and the empty-file check pass.

---

## 5. Evaluation Data: Zero-Shot Benchmarks

The paper trains on COCO-Stuff only and reports mIoU on six unseen
benchmarks (Table 1). We use five of them; A-847 (ADE20K-Full) is left out.
Labels and class names follow CAT-Seg, which ESC-Net builds on, so the
numbers are comparable.

| `BENCHMARK` | Dataset | Classes | Val images | Download |
|---|---|---|---|---|
| `pc459` | PASCAL-Context | 459 | 5,104 | VOC 2010 + context labels |
| `a150` | ADE20K | 150 | 2,000 | direct |
| `pc59` | PASCAL-Context | 59 | 5,104 | VOC 2010 + context labels |
| `pas20` | PASCAL VOC 2012 | 20 | 1,449 | direct |
| `pas20b` | PASCAL VOC 2012 | 20 + background | 1,449 | same files as `pas20` |

- **Class lists** are CAT-Seg's, in `datasets/meta/` (trailing spaces
  removed).
- **PAS-20** ignores background pixels.
- **PAS-20b** scores background as a 21st class. The model is prompted
  with the 20 VOC classes plus 39 PASCAL-Context classes (`voc20b.json`),
  and any prediction of those 39 counts as background.

### 5.1 Download (login node)

Everything goes into `data/eval` (about 4.3 GB of archives). Use `nohup` so
the downloads continue after you log out:

```bash
cd $HOME/scratch/dl-esc-net-reimplementation
mkdir -p data/eval/downloads && cd data/eval/downloads

nohup wget -c http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip > ade.log 2>&1 &
nohup wget -c http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar > voc2012.log 2>&1 &
nohup wget -c http://host.robots.ox.ac.uk/pascal/VOC/voc2010/VOCtrainval_03-May-2010.tar > voc2010.log 2>&1 &
nohup wget -c https://roozbehm.info/pascal-context/trainval.tar.gz > context.log 2>&1 &

tail -f voc2012.log     # Ctrl+C stops watching, not the download
```

If `host.robots.ox.ac.uk` is down, the same VOC 2012 file is at
`http://pjreddie.com/media/files/VOCtrainval_11-May-2012.tar`.

### 5.2 Extract

```bash
cd $HOME/scratch/dl-esc-net-reimplementation/data/eval

nohup sh -c '
unzip -q downloads/ADEChallengeData2016.zip &&
tar xf downloads/VOCtrainval_11-May-2012.tar &&
tar xf downloads/VOCtrainval_03-May-2010.tar &&
tar xzf downloads/trainval.tar.gz -C VOCdevkit/VOC2010 &&
echo done' > extract.log 2>&1 &
```

Both VOC tars extract into the same `VOCdevkit/`. The context labels
(`trainval/*.mat` and `labels.txt`) must end up in `VOCdevkit/VOC2010`.
After extracting, delete `downloads/` to free space (the home quota is
50 GB).

### 5.3 Convert the labels

```bash
cd $HOME/scratch/dl-esc-net-reimplementation
qsub jobs/prepare_eval_data.pbs           # all datasets; or -v DATASET=voc / a150 / pc
```

`scripts/prepare_eval_data.py` follows CAT-Seg's `datasets/prepare_*.py`
and writes:

```text
data/eval/
├── ADEChallengeData2016/annotations_detectron2/validation/*.png    a150: label - 1, 0 -> 255 ignore
└── VOCdevkit/
    ├── VOC2010/annotations_detectron2/pc459_val/*.tif              pc459: 16-bit, label - 1
    ├── VOC2010/annotations_detectron2/pc59_val/*.png               pc59: 59 classes, rest -> 255
    ├── VOC2012/annotations_detectron2/val/*.png                    pas20: background -> 255
    └── VOC2012/annotations_detectron2_bg/val/*.png                 pas20b: background -> 20
```

There are two differences from CAT-Seg, and neither changes the labels:
- **PC-59 source.** CAT-Seg builds PC-59 from `trainval_merged.json`, but
  that download link is dead. Here PC-59 comes from the same `.mat` files
  as PC-459, using the same 59-class mapping. It was checked against
  `labels.txt`.
- **VOC masks.** VOC masks are read from the original `SegmentationClass`,
  so no extra download is needed. CAT-Seg reads `SegmentationClassAug`,
  whose val masks come from the same VOC annotations.

Check the counts against the table above:

```bash
ls data/eval/ADEChallengeData2016/annotations_detectron2/validation | wc -l   # 2000
ls data/eval/VOCdevkit/VOC2010/annotations_detectron2/pc59_val | wc -l        # 5104
ls data/eval/VOCdevkit/VOC2012/annotations_detectron2/val | wc -l             # 1449
```

---

## 6. Evaluation

`evaluate.py` measures mIoU (paper Sec. 4.2). Each prediction is resized
to the original label size, and one confusion matrix is accumulated over
the whole dataset (ignore label skipped). It prints the IoU of every class
and the mIoU. The checkpoint stores the config it was trained with, so
`evaluate.py` always rebuilds the matching model.

### 6.1 Job variables

| Variable | Default | Meaning |
|---|---|---|
| `CHECKPOINT` | `runs/test_vitb16/best.pth` | checkpoint from `train.py` |
| `BENCHMARK` | `coco` | `coco` (COCO-Stuff val, 171 training classes), `pc459`, `a150`, `pc59`, `pas20`, `pas20b`, or `all` (the zero-shot benchmarks) |
| `MAX_IMAGES` | all | first N images of each benchmark |
| `SLIDING` | off | `SLIDING=1`: CAT-Seg's sliding-window inference (Section 6.3) |
| `CHUNK` | config | overrides `esc.class_chunk_size`, e.g. `CHUNK=16` |
| `FP32` | off | `FP32=1`: evaluate without bf16 autocast, even if the checkpoint was trained with it |

**Always set `FP32=1`.** Checkpoints trained with `train.amp_bf16: true`
otherwise evaluate in bf16, whose logits are too coarse for the arg-max:
one test run scored 0.42 mIoU in bf16 and 4.01 in fp32.

### 6.2 Which checkpoint

- **`last.pth`** (the final model) is the clean zero-shot choice and the
  one to report. `best.pth` is picked by COCO-Stuff val mIoU, i.e. on the
  training dataset.
- For run 1 (ViT-L/14, 80k iterations) the two differed by about
  0.1–0.2 mIoU on A-150 and PC-459.

### 6.3 Inference modes

The paper doesn't say how test images are fed, so both modes are
available. Always state which one a reported number used.
- **Single pass (default):** the whole image is resized to 336.
- **`SLIDING=1`:** CAT-Seg's `eval.sh` setting.
  - The image is resized to 640 × 640 and split into 2 × 2 crops of 384
    (stride 256). The whole image is added as a fifth input.
  - Every input is resized to 336.
  - Scores are averaged where crops overlap, then averaged with the
    whole-image scores.

For run 1 (ViT-L/14), sliding window was at most about 1 mIoU better than
single pass on every benchmark.

`BYPASS=no_sam` (SAM blocks skipped, F'_v = F_v) or `BYPASS=no_prompts`
(PPG prompts zeroed) is a diagnostic: it measures how much a trained
checkpoint depends on the SAM pathway, without retraining.

### 6.4 Run

```bash
cd $HOME/scratch/dl-esc-net-reimplementation
CKPT=runs/<run>/last.pth

# quick check (a few minutes)
qsub -v CHECKPOINT=$CKPT,BENCHMARK=pas20,MAX_IMAGES=100,FP32=1 jobs/evaluate.pbs

# COCO-Stuff val, all 5,000 images (sanity check; not reported in the paper)
qsub -v CHECKPOINT=$CKPT,BENCHMARK=coco,FP32=1 jobs/evaluate.pbs

# zero-shot benchmarks, single pass, one job per benchmark
for B in a150 pc59 pas20 pas20b pc459; do
  qsub -v CHECKPOINT=$CKPT,BENCHMARK=$B,FP32=1,CHUNK=16 jobs/evaluate.pbs
done

# zero-shot benchmarks, sliding window, bf16 as for the reported
# run 6 and run 7 numbers (PC-459 needs a longer walltime)
for B in a150 pc59 pas20 pas20b; do
  qsub -v CHECKPOINT=$CKPT,BENCHMARK=$B,CHUNK=16,SLIDING=1 jobs/evaluate.pbs
done
qsub -l walltime=10:00:00 -v CHECKPOINT=$CKPT,BENCHMARK=pc459,CHUNK=16,SLIDING=1 jobs/evaluate.pbs
```

Without `FP32=1`, evaluation uses bf16 if the checkpoint trained with
it. Our single-pass numbers are FP32; the sliding-window numbers of
runs 6 and 7 are bf16 (runs 1 and 4: FP32).

Each log ends with one mIoU per benchmark (`Summary (mIoU)`). Benchmarks
whose data is missing are skipped.

### 6.5 Time and memory

Measured for run 4 (ViT-L/14@336px) on one A100 40 GB, FP32,
`CHUNK=16`, one job per benchmark:

| Mode | A-150 | PC-459 | PC-59 | PAS-20 | PAS-20b |
|---|---|---|---|---|---|
| Single pass | 16 min | 1.9 h | 19 min | 3 min | 6 min |
| Sliding window | 53 min | 6.4 h | 61 min | 9 min | 18 min |
| Sliding window, bf16 (run 7) | 21 min | 2.7 h | 23 min | 4 min | 6 min |

- `jobs/evaluate.pbs` requests 6 h by default. That covers every
  single-pass benchmark and every sliding-window benchmark except
  PC-459, which needs `-l walltime=10:00:00`.
- PC-459 prompts 459 classes. If it runs out of memory, use a smaller
  `CHUNK` (slower, same results).
