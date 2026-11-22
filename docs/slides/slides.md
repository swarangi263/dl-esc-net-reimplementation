---
marp: true
size: 16:9
paginate: true
title: Reimplementing ESC-Net
style: |
  section {
    font-family: "Helvetica Neue", Arial, sans-serif;
    background: #ffffff;
    color: #132b42;
    padding: 28px 44px 34px 44px;
    font-size: 22px;
    line-height: 1.3;
    justify-content: flex-start;
  }
  h1 { font-size: 36px; font-weight: 700; color: #132b42; margin: 0 0 2px 0; }
  h2 { font-size: 22px; font-weight: 700; color: #0e7f88; margin: 0 0 12px 0; }
  h3 { font-size: 21px; color: #132b42; margin: 8px 0 2px 0; }
  strong { color: #132b42; }
  p, li { margin: 3px 0; }
  ul { padding-left: 22px; margin: 4px 0; }
  .muted { color: #5b6b7b; font-size: 17px; }
  section::after {
    content: "0" attr(data-marpit-pagination);
    color: #5b6b7b; font-size: 15px; right: 30px; bottom: 14px;
  }
  table { border-collapse: collapse; font-size: 18px; margin: 4px 0 8px 0; }
  th { background: #132b42; color: #fff; font-weight: 700; padding: 6px 10px; border: 1px solid #dde3e8; }
  td { padding: 5px 10px; border: 1px solid #dde3e8; background: #fff; }
  tr:has(strong) td { background: #e6f2f2; }
  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; align-items: start; }
  .cols.w6040 { grid-template-columns: 1.35fr 1fr; }
  .cols img, .full img { width: 100%; }
  .callout { border-left: 5px solid #0e7f88; background: #f2f7f8; padding: 6px 14px; margin-top: 8px; font-size: 19px; }
  .callout.warn { border-left-color: #c2552f; background: #fbf3ef; }
  .chip { display: inline-block; padding: 3px 12px; border-radius: 6px; border: 2px solid; font-size: 18px; font-weight: 600; margin: 2px 2px; }
  .clip { border-color: #2a6fb0; background: #eaf2fb; color: #1d4f80; }
  .sam  { border-color: #c2552f; background: #fbeee8; color: #8f3a1d; }
  .new  { border-color: #0e7f88; background: #e6f2f2; color: #0b5f66; }
  .arrow { color: #5b6b7b; font-weight: 700; margin: 0 4px; }
  .card { background: #f5f7f9; border-radius: 10px; padding: 10px 14px; }
  .card h3 { margin-top: 0; }
  .big { font-size: 44px; font-weight: 800; color: #0e7f88; line-height: 1; }

  section.title { background: #132b42; color: #fff; justify-content: center; padding: 60px 80px; }
  section.title h1 { color: #fff; font-size: 60px; line-height: 1.08; margin-bottom: 18px; }
  section.title p { color: #fff; }
  section.title em { color: #9fd3d8; }
  section.title .sub { color: #9fd3d8; font-size: 25px; margin-bottom: 28px; }
  section.title .small { color: #c4d1dc; font-size: 18px; margin-top: 28px; }
  section.title::after { content: ""; }
---

<!-- _class: title -->
<!-- _paginate: false -->

# Reimplementing<br>ESC-Net

<p class="sub">Reimplementation of <em>Effective SAM Combination for Open-Vocabulary Semantic Segmentation</em> (Lee et al., CVPR 2025 · arXiv:2411.14723)</p>

Jain Tejasvita, Priyanka Srinivas,
Tirumala Anil Ananya, Satpute Swarangi Sandeep

<p class="small">AI6103 Deep Learning &amp; Applications<br>Nanyang Technological University</p>

<!--
[~10 s]
Hi everyone. We rebuilt ESC-Net, a CVPR 2025 open-vocabulary segmentation model, from scratch in PyTorch. I'll cover how it works, what we had to decide ourselves, how close we got, and what our experiments say about SAM.
-->

---

# Segmentation from category names
## Any list of words in → a label for every pixel out

<div class="full">

![](docs/figures/slides/task.png)

</div>

<div class="cols" style="grid-template-columns: 1fr 1fr 1.25fr; gap: 14px; margin-top: 10px;">
<div class="card">

### <span class="chip clip">CLIP</span> knows *what*
Matches patches to words, but its maps are coarse

</div>
<div class="card">

### <span class="chip sam">SAM</span> knows *where*
Sharp masks from prompts, but can't name a class

</div>
<div class="card">

### <span class="chip new">ESC-Net</span> combines them
CLIP maps become **pseudo prompts** for SAM's decoder blocks. SAM's heavy image encoder is never run

</div>
</div>

<span class="muted">Train on COCO-Stuff (171 classes) → test zero-shot on 5 benchmarks with 20 to 459 classes</span>

<!--
[~30 s]
The task: give the model an image and any list of class names, and it labels every pixel. The vocabulary changes at test time, so there is no fixed output layer. We train on COCO-Stuff and test zero-shot on five other benchmarks.
CLIP knows what is in the image but localises poorly. SAM draws sharp masks but cannot name anything. ESC-Net turns CLIP's similarity maps into fake prompts that drive SAM's lightweight decoder blocks, so it never runs SAM's expensive image encoder.
-->

---

# Our pipeline: four ESC blocks on CLIP features

<div class="full">

![](docs/figures/escnet_architecture.png)

</div>

<span class="chip clip">CLIP image/text</span><span class="arrow">→</span><span class="chip clip">cosine correlation</span><span class="arrow">→</span><span class="chip new">PPG: k-means, ≤5 points + masks / class</span><span class="arrow">→</span><span class="chip sam">SAM two-way blocks</span><span class="arrow">→</span><span class="chip new">VLF: Swin + language attn</span><span class="arrow">→</span><span class="chip new">U-Net decoder</span>

<span class="muted">■ blue = pretrained CLIP · ■ orange = pretrained SAM · ■ teal = new layers we built and trained · repeated ×4 with a residual correlation update</span>

<!--
[~40 s]
Here is our implementation. CLIP encodes the image and the class names, and their cosine similarity gives one map per class.
In each ESC block, the Pseudo Prompt Generator thresholds those maps and runs k-means to get up to five points and masks per class. Those go into pretrained SAM decoder blocks along with the CLIP features.
Vision-Language Fusion then refines each class map, using window attention over space and attention over the class names. The result is added back to the correlation, and this repeats four times. A small U-Net decoder with CLIP skip connections produces the final masks.
-->

---

<style scoped>
table { font-size: 22px; width: 100%; margin-top: 14px; }
th { padding: 10px 14px; }
td { padding: 11px 14px; }
.big { font-size: 64px; }
.foot { margin-top: 22px; font-size: 22px; }
</style>

# What the paper left for us to decide

| Gap in the paper | Our reconstruction |
|---|---|
| Fusing a *variable* number of per-class SAM outputs | Class **mean** + 1×1 conv (order-invariant; paper writes concatenation) |
| 4 ESC blocks, but SAM has only 2 decoder layers | Initialise from SAM layers 0, 1, 0, 1, each fine-tuned separately |
| PPG softmax axis, temperature, threshold | Softmax over classes, T = 0.01, α = 0.5; empty clusters masked |
| Progressive refinement between blocks | C ← C + h(E), with h **zero-initialised** |
| Dense CLIP features, fine-tuning, training recipe | CAT-Seg: value-path last layer, Q/V tuning, BCE, cosine LR, 80k × batch 4 |
| 171–459 classes on one 40 GB A100 | Chunks of 16 classes + activation checkpointing, bf16 |

<div class="cols foot" style="grid-template-columns: auto 1fr; gap: 18px; align-items: center;">
<div class="big">454M</div>
<div>parameters in our ViT-L model vs <b>451.3M</b> in the paper. Every setting is tagged <code>[paper]</code> or <code>[not in paper]</code> in <code>configs/escnet.yaml</code></div>
</div>

<!--
[~30 s]
The paper describes the architecture but not every detail, so much of the project was filling gaps. SAM gives one feature map per class, and we average them so any vocabulary size works. SAM has two decoder layers but ESC-Net needs four blocks, so we initialise them 0, 1, 0, 1. The prompt settings were our choice, and where the paper points to CAT-Seg, we followed CAT-Seg's code. Our final model has 454 million parameters, almost exactly the paper's 451.
-->

---

<style scoped>
.cols { grid-template-columns: 1.55fr 1fr; gap: 18px; }
table { font-size: 19px; width: 100%; }
td { padding: 8px 10px; }
.callout { font-size: 19px; }
</style>

# Six full training runs, one big step

## ViT-L/14 · COCO-Stuff · 80k iterations · batch 4 · 336 px · ~2 days each on NSCC A100

<div class="cols">
<div>

![](docs/figures/slides/runs_a150.png)

</div>
<div>

| Run | What changed |
|---|---|
| 1 | Baseline (224px CLIP, resized) |
| 2 | Spatial softmax + grad clipping |
| 3 | 336px CLIP, class softmax |
| 4 | **Dense CLIP + pre-norm VLF 384 + Q/V tuning** |
| 5 | Raw (unnormalised) F<sub>v</sub> |
| 6 | **Learned skip upsampling (ablation P)** |

<div class="callout">A pilot with pre-norm + Q/V alone matched runs 1–3 → the jump comes from <b>dense CLIP features</b> and the narrower VLF</div>

</div>
</div>

<!--
[~35 s]
We trained six full ViT-Large models. Runs 1 to 3 tried the softmax axis and CLIP resolution, and all landed around 28 on ADE-150.
Run 4 was the big step, plus 5 points: dense CLIP features, pre-norm fusion, Q/V-only tuning and a narrower fusion width. A pilot showed the gain comes from the dense features and width.
Run 5 changed feature normalisation and made no difference. Run 6 added learned skip upsampling, which won our small-scale ablations, and it gave another 0.8, reaching 35.0 with sliding windows.
-->

---

<style scoped>
.cols { grid-template-columns: 1.15fr 1fr; gap: 18px; margin-top: 14px; }
table { font-size: 20px; width: 100%; }
th { padding: 9px 6px; font-size: 17px; white-space: nowrap; }
td:first-child { white-space: nowrap; }
td { padding: 10px 8px; }
.callout { font-size: 20px; margin-top: 16px; }
</style>

# Run 6 is our best model; the gap grows with vocabulary
## Best of six runs vs. CAT-Seg and the published ESC-Net (zero-shot mIoU, %)

<div class="cols">
<div>

| mIoU (%) | A-150 | PC-459 | PC-59 | PAS-20 | PAS-20b |
|---|---|---|---|---|---|
| Run 4, sliding | 34.23 | 17.48 | 58.82 | 96.67 | 79.93 |
| **Run 6, single** | **34.18** | **17.36** | **58.53** | **97.08** | **79.77** |
| **Run 6, sliding** | **35.04** | **17.95** | **59.29** | **96.67** | **79.68** |
| CAT-Seg (ours) | 37.79 | 23.76 | 61.93 | 96.97 | 82.45 |
| ESC-Net (paper) | 41.80 | 27.00 | 65.60 | 98.30 | 86.30 |

<div class="callout warn"><b>Evaluation check:</b> released CAT-Seg weights match their paper within 0.11 on 4/5 benchmarks, but <b>PC-59 is 1.1–1.4 low</b>, which points to our PC-59 label conversion, not the model</div>

</div>
<div>

![](docs/figures/slides/gap_share.png)

</div>
</div>

<!--
[~40 s]
Run 6 is our best model: 35.0 on ADE-150 and 18.0 on PC-459 with sliding windows, and 97.1 on PASCAL-20 in a single pass.
The chart shows each score as a share of the published ESC-Net. On 20 classes we're at 98 percent. As the vocabulary grows, we fall further behind, down to 66 percent on 459 classes. The black ticks show CAT-Seg, which our model is meant to beat, and it is still ahead of us.
To make sure this is real, we re-ran released CAT-Seg weights on our data. Four benchmarks match their paper, so our evaluation is sound. PC-59 is off by more than a point, which points to our label conversion.
-->

---

# What the refinement actually does

<div style="text-align: center;">

![h:540](docs/figures/slides/qualitative.png)

</div>

<span class="muted">Same Run 6 checkpoint. "CLIP correlation only" = argmax of its CLIP correlation before the ESC blocks and decoder.</span>

<!--
[~25 s]
This shows what the ESC blocks and decoder add. The third column is the argmax of CLIP's correlation from the same trained model, before any refinement: noisy and blotchy. The last column is our full model. Regions become clean and boundaries follow the objects: on the beach, mIoU goes from 69 to 95; on the playground, from 60 to 80. Small objects like the sink items are still hard.
-->

---

# Ablations: what helps, and does SAM?

## ViT-B/16 · 20k iterations · one seed (grey band ≈ ±0.5 noise)

<div class="cols">
<div>

![](docs/figures/ablations_b16.png)

</div>
<div>

![](docs/figures/slides/sam_check.png)

</div>
</div>

<div class="cols" style="gap: 14px;">
<div class="callout">Most changes are within noise and benchmark-dependent. <b>P (skip upsampling)</b> stood out (+0.89 A-150) and <b>transferred to ViT-L</b>: Run 6 = +0.83 over Run 5</div>
<div class="callout warn"><b>Pretrained SAM ≈ random SAM</b> in our model (paper: +13.4). Only per-class guidance relies on SAM. Likely cause: just <b>~12% of classes get a prompt</b></div>
</div>

<!--
[~40 s]
To test ideas cheaply, we ran short ViT-Base ablations. On the left, most changes sit inside the noise band and help one benchmark but not the other. Skip upsampling, P, stood out, and when we scaled it up as Run 6 it gave the same gain at full size, so the small experiments do predict.
On the right is ESC-Net's central claim, that SAM helps. Swapping pretrained SAM for random weights changes almost nothing, where the paper reports 13 points. Skipping SAM at test time also changes nothing, except in model L, where each class gets its own SAM feature. Our best explanation: only about 12 percent of classes receive any prompt, so SAM has little to refine.
-->

---

<style scoped>
.card { padding: 22px 22px; min-height: 230px; }
.card h3 { font-size: 23px; margin-top: 10px; }
.card p { font-size: 21px; }
.big { font-size: 72px; }
h3 { font-size: 24px; margin-top: 26px; }
li { font-size: 23px; margin: 8px 0; }
</style>

# Key findings and next steps
## A working, documented reimplementation, with a remaining gap we can now locate

<div class="cols" style="grid-template-columns: 1fr 1fr 1fr; gap: 16px;">
<div class="card">

<div class="big">35.04</div>

### A-150, our best (Run 6)
+6.8 over our first run; 2.8 below CAT-Seg, 6.8 below the paper

</div>
<div class="card">

<div class="big">+5</div>

### from dense CLIP features
The biggest lever by far; other changes are small and benchmark-dependent

</div>
<div class="card">

<div class="big">≈ 0</div>

### gain from pretrained SAM
The paper's main claim doesn't reproduce yet; few classes get prompts

</div>
</div>

### Next
- **Denser pseudo prompts** so SAM sees more classes; per-class SAM fusion at ViT-L
- **Fix PC-59 label conversion**; per-class IoU on A-150 / PC-459 to locate the large-vocabulary gap
- Repeated seeds, so small ablation differences can be trusted

<!--
[~25 s]
To sum up: we have a working, documented reimplementation. Our best model reaches 35 on ADE-150, about 7 points above our first run but still below the paper. Dense CLIP features were the biggest win, and the SAM benefit the paper reports doesn't yet show up in our model.
Next, we want denser prompts so SAM actually sees most classes, a fix for the PC-59 conversion, and repeated seeds. Thank you, happy to take questions.
-->
