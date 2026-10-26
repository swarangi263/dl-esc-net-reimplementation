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
├── evaluate.pbs
└── prepare_eval_data.pbs
```

`train.pbs` and `evaluate.pbs` are described in Section 7,
`prepare_eval_data.pbs` in Section 8.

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
16. prepare_eval_data.pbs, then evaluate.pbs with BENCHMARK=all (Section 8)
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
| Gradient clipping | L2 norm of all gradients ≤ 0.01 | not in paper (CAT-Seg) |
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
one confusion matrix is accumulated over the whole dataset (ignore
label skipped). It prints the IoU of every class and the mIoU.

```bash
qsub jobs/evaluate.pbs                                                     # runs/test_vitb16/best.pth, all 5,000 COCO-Stuff val images
qsub -v CHECKPOINT=runs/vitl14/best.pth jobs/evaluate.pbs                  # full run
qsub -v CHECKPOINT=runs/test_vitb16/best.pth,MAX_IMAGES=200 jobs/evaluate.pbs   # quick check
```

Job variables:

| Variable | Default | Meaning |
|---|---|---|
| `CHECKPOINT` | `runs/test_vitb16/best.pth` | checkpoint from `train.py` |
| `BENCHMARK` | `coco` | `coco`, `a847`, `pc459`, `a150`, `pc59`, `pas20`, `pas20b`, or `all` (the six zero-shot benchmarks, Section 8) |
| `MAX_IMAGES` | all | first N images of each benchmark |
| `SLIDING` | off | `SLIDING=1`: CAT-Seg's sliding-window inference (Section 8.4) |
| `CHUNK` | config | overrides `esc.class_chunk_size`, e.g. `CHUNK=64` if A-847 / PC-459 run out of memory |
| `FP32` | off | `FP32=1`: evaluate without bf16 autocast, even if the checkpoint was trained with it |

---

## 8. Zero-Shot Evaluation Datasets

The paper trains on COCO-Stuff only and reports mIoU on six unseen
benchmarks (Table 1). Labels and class names follow CAT-Seg, which
ESC-Net builds on, so the numbers are comparable.

| `BENCHMARK` | Dataset | Classes | Val images | Download |
|---|---|---|---|---|
| `a847` | ADE20K-Full | 847 | 2,000 | registration required |
| `pc459` | PASCAL-Context | 459 | 5,104 | VOC 2010 + context labels |
| `a150` | ADE20K | 150 | 2,000 | direct |
| `pc59` | PASCAL-Context | 59 | 5,104 | VOC 2010 + context labels |
| `pas20` | PASCAL VOC 2012 | 20 | 1,449 | direct |
| `pas20b` | PASCAL VOC 2012 | 20 + background | 1,449 | same files as `pas20` |

- **Class lists** are CAT-Seg's, in `datasets/meta/` (trailing spaces
  removed).
- **PAS-20** ignores background pixels.
- **PAS-20b** scores background as a 21st class. The model is
  prompted with the 20 VOC classes plus 39 PASCAL-Context classes
  (`voc20b.json`), and any prediction of those 39 counts as
  background.

### 8.1 Download (login node)

Everything goes into `data/eval` (about 4.3 GB of archives). Use
`nohup` so the downloads continue after you log out:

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

**A-847 (ADE20K-Full):**
- Register at https://groups.csail.mit.edu/vision/datasets/ADE20K/request_data/.
- Download `ADE20K_2021_17_01.zip` into `data/eval/downloads`.
- Until then, `BENCHMARK=all` skips A-847.

### 8.2 Extract

```bash
cd $HOME/scratch/dl-esc-net-reimplementation/data/eval

nohup sh -c '
unzip -q downloads/ADEChallengeData2016.zip &&
tar xf downloads/VOCtrainval_11-May-2012.tar &&
tar xf downloads/VOCtrainval_03-May-2010.tar &&
tar xzf downloads/trainval.tar.gz -C VOCdevkit/VOC2010 &&
echo done' > extract.log 2>&1 &

# once you have it:
nohup unzip -q downloads/ADE20K_2021_17_01.zip > extract_847.log 2>&1 &
```

Both VOC tars extract into the same `VOCdevkit/`. The context labels
(`trainval/*.mat` and `labels.txt`) must end up in
`VOCdevkit/VOC2010`. After extracting, delete `downloads/` to free
space.

### 8.3 Convert the labels

```bash
git pull
module load miniforge3
conda activate $HOME/scratch/conda_envs/escnet
pip install scipy                         # reads the PASCAL-Context .mat files
qsub jobs/prepare_eval_data.pbs           # all datasets; or -v DATASET=voc / a150 / pc / a847
```

`scripts/prepare_eval_data.py` follows CAT-Seg's
`datasets/prepare_*.py` and writes:

```text
data/eval/
├── ADEChallengeData2016/annotations_detectron2/validation/*.png    a150: label - 1, 0 -> 255 ignore
├── ADE20K_2021_17_01/images_detectron2/validation/*.jpg           a847: shorter side resized to 512
├── ADE20K_2021_17_01/annotations_detectron2/validation/*.tif       a847: 16-bit, 65535 ignore
└── VOCdevkit/
    ├── VOC2010/annotations_detectron2/pc459_val/*.tif              pc459: 16-bit, label - 1
    ├── VOC2010/annotations_detectron2/pc59_val/*.png               pc59: 59 classes, rest -> 255
    ├── VOC2012/annotations_detectron2/val/*.png                    pas20: background -> 255
    └── VOC2012/annotations_detectron2_bg/val/*.png                 pas20b: background -> 20
```

There are two differences from CAT-Seg, and neither changes the
labels:
- **PC-59 source.** CAT-Seg builds PC-59 from `trainval_merged.json`,
  but that download link is dead. Here PC-59 comes from the same
  `.mat` files as PC-459, using the same 59-class mapping. It was
  checked against `labels.txt`.
- **VOC masks.** VOC masks are read from the original
  `SegmentationClass`, so no extra download is needed. CAT-Seg reads
  `SegmentationClassAug`, whose val masks come from the same VOC
  annotations.

Check the counts against the table above:

```bash
ls data/eval/ADEChallengeData2016/annotations_detectron2/validation | wc -l   # 2000
ls data/eval/VOCdevkit/VOC2010/annotations_detectron2/pc59_val | wc -l        # 5104
ls data/eval/VOCdevkit/VOC2012/annotations_detectron2/val | wc -l             # 1449
```

### 8.4 Run

```bash
qsub -v CHECKPOINT=runs/vitl14/best.pth,BENCHMARK=all jobs/evaluate.pbs
qsub -v CHECKPOINT=runs/vitl14/best.pth,BENCHMARK=all,SLIDING=1 jobs/evaluate.pbs
qsub -v CHECKPOINT=runs/test_vitb16/best.pth,BENCHMARK=pas20,MAX_IMAGES=100 jobs/evaluate.pbs   # quick check
```

The log ends with one mIoU per benchmark (`Summary (mIoU)`).

**Inference modes.** The paper doesn't say how test images are fed,
so both modes are available. Always state which one a reported number
used.
- **Single pass (default):** the whole image is resized to 336.
- **`SLIDING=1`:** CAT-Seg's `eval.sh` setting.
  - The image is resized to 640 × 640 and split into 2 × 2 crops of
    384 (stride 256). The whole image is added as a fifth input.
  - Every input is resized to 336.
  - Scores are averaged where crops overlap, then averaged with the
    whole-image scores.
  - This is about 5× slower and uses more memory.

**Memory.** A-847 and PC-459 prompt 847 and 459 classes. If they run
out of memory, add `CHUNK=64`. That's slower but gives the same
results.
