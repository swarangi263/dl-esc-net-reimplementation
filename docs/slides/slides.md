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

<p class="sub">Reimplementation of <em>Effective SAM Combination for Open-Vocabulary Semantic Segmentation</em><br>(https://arxiv.org/abs/2411.14723)</p>

Jain Tejasvita, Priyanka Srinivas,<br>
Tirumala Anil Ananya, Satpute Swarangi Sandeep

<p class="small">AI6103 Deep Learning &amp; Applications<br>Nanyang Technological University</p>

<!--
TIME: 15 seconds
We reimplemented ESC-Net, based on Effective SAM Combination for Open-Vocabulary Semantic Segmentation. We will explain the model, the choices behind our seven training runs, and what the final benchmark results tell us about reproducing the paper.
Paper: https://arxiv.org/abs/2411.14723. Cover wording and author order follow the user’s reference image.
-->

---

# Segmentation from category names

<div class="full">

![w:1140](../figures/slides/task.png)

</div>

## CLIP supplies category meaning. SAM refines spatial features.

<p class="muted">Assign a semantic category to every pixel, without target-dataset fine-tuning.</p>

<!--
TIME: 30 seconds
The task is to assign a category to every pixel using names supplied at inference. We train on COCO-Stuff, then evaluate on five target benchmarks without additional fine-tuning. CLIP connects language to image features, but its global pretraining does not directly provide detailed segmentation. SAM uses spatial prompts, but does not independently assign arbitrary category names. ESC-Net connects these capabilities by generating prompts automatically from image–text correlations.
Source: DL_Report (1).pdf supplied by the user, main report and appendix. 
Visual source: repository docs/figures/slides/task.png. The image illustrates image input, supplied class names, and segmentation output.
-->

---

# The ESC-Net implementation

<div class="full">

![w:1150](../figures/escnet_architecture.png)

</div>

## Four ESC blocks. SAM image encoder omitted.

Run 7 uses per-class VLF guidance; the inter-block feature remains a class mean.

<p class="muted">Class-mean fusion adapts the paper's concatenation step and is not generally equivalent.</p>

<!--
TIME: 50 seconds
CLIP first produces image features and text features. Their cosine similarity gives a spatial correlation map for each class. The pseudo prompt generator thresholds and clusters these maps into points and masks. SAM’s prompt encoder and two-way transformer use these prompts to refine the image features. Vision–language fusion combines the refined features with the correlations and text guidance. Four ESC blocks repeat this process before a decoder with CLIP skip connections predicts the masks. We omit SAM’s image encoder. Run seven supplies per-class SAM features to VLF, while retaining the class mean between blocks. One important adaptation is class-mean fusion: we average the class-conditioned SAM features before projection, while the paper describes concatenation. This supports variable vocabulary sizes, but is not generally equivalent to the published equation.
Source: DL_Report (1).pdf supplied by the user, main report and appendix. Architecture asset: docs/figures/escnet_architecture.png.
-->

---

# Seven full training runs

<style scoped>
table { width: 100%; font-size: 23px; }
td, th { padding: 10px 12px; }
</style>

| Run | Main configuration change |
|---|---|
| 1 | 224px CLIP, standard features, post-norm VLF |
| 2 | Spatial prompt softmax and gradient clipping |
| 3 | Native 336px CLIP, class softmax restored |
| 4 | Dense features, pre-norm, Q/V tuning, VLF width 384 |
| 5 | Raw vision input replaces L2-normalized input |
| 6 | Learned upsampling in decoder skip pathways |
| 7 | Training augmentation and per-class SAM guidance in VLF |

<p class="muted">COCO-Stuff, 336 × 336, batch four, 80k budget, NSCC A100. Run 7 selects its 75k checkpoint.</p>

<!--
TIME: 40 seconds
We trained seven full configurations on NSCC A100 GPUs, using 336-pixel inputs, batch size four, and an 80-thousand-iteration budget. Runs one to three establish the implementation and native-resolution backbone. Run four combines dense features, pre-normalization, query/value-only tuning, and a narrower VLF. Run five retains raw vision magnitudes. Run six adds learned skip upsampling. Run seven adds crop, color, and flip augmentation together with per-class SAM guidance. Its VLF receives each class’s own SAM features, while the next ESC block still receives the shared mean. We cannot separate these two changes.
Source: docs/RESULTS.md at 2d30f3b.
-->

---

# Run 7 leads on four of five benchmarks

<style scoped>
table { width: 100%; font-size: 23px; }
td, th { padding: 10px 12px; }
</style>

| Model / inference | A-150 | PC-459 | PC-59 | PAS-20 | PAS-20b |
|---|---:|---:|---:|---:|---:|
| Run 6 / single | 34.18 | 17.36 | 58.53 | **97.08** | 79.77 |
| Run 6 / sliding | 35.04 | 17.95 | 59.29 | 96.67 | 79.68 |
| Run 7 / single | 34.79 | 17.72 | 59.99 | 96.47 | 79.78 |
| Run 7 / sliding | **36.21** | **18.10** | **61.07** | 96.42 | **79.99** |
| CAT-Seg / re-evaluated | 37.79 | 23.76 | 61.93 | 96.97 | 82.45 |
| ESC-Net / published | 41.80 | 27.00 | 65.60 | 98.30 | 86.30 |

## Run 7 vs Run 6, sliding windows: +1.17 A-150, +1.78 PC-59

<p class="muted">mIoU (%). Bold marks our best results. CAT-Seg uses released ViT-L weights and its original sliding-window code on our data.</p>

<!--
TIME: 50 seconds
Run seven’s completed sliding-window evaluation reaches 36.21 on A-150, 18.10 on PC-459, 61.07 on PC-59, 96.42 on PAS-20, and 79.99 on PAS-20b. These are our strongest recorded scores on four of the five benchmarks. Compared with Run six’s sliding windows, the gains are 1.17, 0.15, and 1.78 points on the three contextual datasets, and 0.31 on PAS-20b. PAS-20 decreases by 0.25, and Run six’s single-pass score of 97.08 remains our best there. We still fall below published ESC-Net. CAT-Seg re-evaluation reveals a PC-59 discrepancy, so we interpret that remaining gap cautiously.
Sources: docs/RESULTS.md at 2d30f3b; final Run 7 sliding-window PC-459, PAS-20 and PAS-20b scores supplied by the user in chat.
-->

---

# Ablation gains depend on the benchmark

<p class="muted">ViT-B/16, nominal 20k budget. Change from reference I in mIoU points.</p>

| Modification | A-150 | PC-459 |
|---|---:|---:|
| Per-class SAM guidance | +0.41 | −0.14 |
| Raw vision input | +0.27 | −0.04 |
| Learned skip upsampling | +0.89 | −0.15 |

## Learned skips vs their raw-input parent: +0.62 A-150, −0.11 PC-459

SAM bypass lowers A-150 by **1.33 points** with per-class guidance.

<p class="muted">Individual runs without repeated-seed uncertainty estimates. Bypass changes inference on the same checkpoint, without retraining.</p>

<!--
TIME: 45 seconds
The smaller-backbone ablations show why one benchmark is not enough. Per-class SAM guidance, raw vision input, and learned skip upsampling all improve A-150 relative to reference I, but slightly reduce PC-459. Learned skips build on the raw-input configuration, so their direct effect is plus 0.62 on A-150 and minus 0.11 on PC-459. SAM bypass also depends on the connection: per-class guidance drops from 26.49 to 25.16 when SAM is bypassed. These tests remove a pathway only during evaluation. They are not separately trained models without SAM, and individual runs do not establish statistical significance.
Source: DL_Report (1).pdf supplied by the user, main report and appendix. Reference I: A-150 26.08, PC-459 12.60. Skip upsampling builds on raw-input experiment O. Chart values are mIoU percentage points.
-->

---

# Qualitative results on A-150

<div style="text-align: center;">

![h:430](../figures/qualitative_a150_run7.png)

</div>

## Run 7 reduces fragmentation in these examples

<p class="muted">Cluttered objects remain difficult. Raw CLIP precedes both ESC blocks and the decoder.</p>

<!--
TIME: 40 seconds
These are the updated Run seven examples. The rows show the input, ground truth, raw CLIP correlation prediction, and final segmentation from the same checkpoint. The final masks are less fragmented and better reflect the large regions in these scenes. The last example still contains spurious regions around the tables and misses small objects. The thin table legs are black in the ground truth, so those pixels are ignored in evaluation. This comparison illustrates the complete refinement pathway: the raw CLIP prediction precedes both the ESC blocks and decoder, so it does not isolate SAM’s contribution.
Sources: user-supplied qualitative_a150_run7.png and DL_Report (2).pdf, Figure 3.
-->

---

<!-- _class: title -->

<style scoped>
h1 { font-size: 40px !important; }
h2 { color: #9fd3d8; }
table { font-size: 23px; width: 100%; }
td { background: #132b42; color: white; padding: 8px 12px; }
</style>

# What the reproduction establishes

## Run 7: our strongest scores on four benchmarks

| Benchmark | Run 7 vs Run 6, sliding-window mIoU points |
|---|---:|
| A-150 | +1.17 |
| PC-459 | +0.15 |
| PC-59 | +1.78 |
| PAS-20 | −0.25 |
| PAS-20b | +0.31 |

Below published ESC-Net. Augmentation and SAM guidance change together.

<p class="small">PAS-20 remains strongest with Run 6 single pass. Single-run measurements limit causal conclusions.</p>

<!--
TIME: 30 seconds
The completed evaluation shows that Run seven achieves our strongest recorded results on four of five benchmarks. Compared with Run six using the same sliding-window inference mode, A-150 improves by 1.17 points, PC-459 by 0.15, PC-59 by 1.78, and PAS-20b by 0.31. PAS-20 decreases by 0.25, with Run six’s single-pass score remaining our strongest there. We still trail published ESC-Net. Because augmentation and per-class SAM guidance change together, these results support their combined configuration rather than either component alone. Thank you.
Sources: docs/RESULTS.md and final Run 7 sliding-window scores supplied by the user. Chart compares the same inference mode for both runs.
-->
