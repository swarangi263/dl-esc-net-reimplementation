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
Tirumala Ananya Anil, Satpute Swarangi Sandeep

<p class="small">AI6103 Deep Learning &amp; Applications<br>Nanyang Technological University</p>

<!--
TIME: 15 seconds
We reimplemented ESC-Net, based on Effective SAM Combination for Open-Vocabulary Semantic Segmentation. We will explain the model, the choices behind our seven training runs, and what the final benchmark results tell us about reproducing the paper.
Paper: https://arxiv.org/abs/2411.14723. Cover wording and author order follow the user’s reference image.
-->

---

<style scoped>
h1 { margin-bottom: 0; }
h2 { margin: 0 0 6px 0; }
.cols { grid-template-columns: 1fr 1fr 1.25fr; gap: 12px; margin-top: 6px; }
.card { padding: 8px 12px; }
.card h3 { font-size: 19px; margin: 0 0 2px 0; }
.card p { font-size: 17px; margin: 0; line-height: 1.25; }
.chip { font-size: 15px; padding: 1px 8px; }
.muted { font-size: 15px; margin-top: 6px; }
</style>

# Segmentation from category names
## Any list of words in → a label for every pixel out

<div style="text-align: center;">

![h:300](../figures/slides/task.png)

</div>

<div class="cols">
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
CLIP maps become **pseudo prompts** for SAM's decoder blocks; SAM's image encoder is never run

</div>
</div>

<p class="muted">Train on COCO-Stuff (171 classes) → test zero-shot on 5 benchmarks with 20 to 459 classes</p>

<!--
TIME: 30 seconds
The task is to assign a category to every pixel using names supplied at inference. We train on COCO-Stuff, then evaluate on five target benchmarks without additional fine-tuning. CLIP connects language to image features, but its global pretraining does not directly provide detailed segmentation. SAM uses spatial prompts, but does not independently assign arbitrary category names. ESC-Net connects these capabilities by generating prompts automatically from image–text correlations.
-->

---

# The ESC-Net implementation

<div class="full">

![w:1150](../figures/escnet_architecture.png)

</div>

<span class="chip clip">CLIP image/text</span><span class="arrow">→</span><span class="chip clip">cosine correlation</span><span class="arrow">→</span><span class="chip new">PPG: k-means, ≤5 points + masks / class</span><span class="arrow">→</span><span class="chip sam">SAM two-way blocks</span><span class="arrow">→</span><span class="chip new">VLF: Swin + language attn</span><span class="arrow">→</span><span class="chip new">U-Net decoder</span>

<span class="muted">■ blue = pretrained CLIP · ■ orange = pretrained SAM · ■ teal = new layers we built and trained · repeated ×4 with a residual correlation update</span>
<p class="muted">No SAM image encoder. Run 7 uses per-class SAM guidance in VLF and retains the class mean between blocks. Mean fusion is not generatlly equivalent to the paper's concatenation.</p>

<!--
TIME: 50 seconds
CLIP first produces image features and text features. Their cosine similarity gives a spatial correlation map for each class. The pseudo prompt generator thresholds and clusters these maps into points and masks. SAM’s prompt encoder and two-way transformer use these prompts to refine the image features. Vision–language fusion combines the refined features with the correlations and text guidance. Four ESC blocks repeat this process before a decoder with CLIP skip connections predicts the masks. We omit SAM’s image encoder. Run seven supplies per-class SAM features to VLF, while retaining the class mean between blocks. One important adaptation is class-mean fusion: we average the class-conditioned SAM features before projection, while the paper describes concatenation. This supports variable vocabulary sizes, but is not generally equivalent to the published equation.
Source: DL_Report (1).pdf supplied by the user, main report and appendix. Architecture asset: docs/figures/escnet_architecture.png.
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
The paper leaves many details open, so much of the project was filling gaps. We average SAM's per-class features so any vocabulary size works, and initialise four blocks from SAM's two layers as 0, 1, 0, 1. Where the paper points to CAT-Seg, we followed CAT-Seg's code. Our model has 454 million parameters, almost exactly the paper's 451.
-->

---

<style scoped>
.cols { grid-template-columns: 1.55fr 1fr; gap: 18px; }
table { font-size: 19px; width: 100%; }
td { padding: 6px 10px; }
.callout { font-size: 18px; }
</style>

# Seven full training runs, one big step

## ViT-L/14 · COCO-Stuff · 80k iterations · batch 4 · 336 px · ~2 days each on NSCC A100

<div class="cols">
<div>

![](../figures/slides/runs_a150.png)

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
| 7 | **CAT-Seg augmentation + per-class SAM in VLF (ablation L)** |

<div class="callout">A pilot with pre-norm + Q/V alone matched runs 1–3 → the jump comes from <b>dense CLIP features</b> and the narrower VLF</div>

</div>
</div>

<!--
[~40 s]
We trained seven full ViT-Large models. Runs 1 to 3 tried the softmax axis and CLIP resolution, and all landed around 28 on ADE-150.
Run 4 was the big step, plus 5 points: dense CLIP features, pre-norm fusion, Q/V-only tuning and a narrower fusion width. A pilot showed the gain comes from the dense features and width.
Run 5 made no difference. Run 6 added learned skip upsampling from our small-scale ablations, plus 0.8. Run 7 added CAT-Seg's training augmentation and per-class SAM features, reaching 36.2 with sliding windows. Interestingly, its COCO validation score went down while the zero-shot scores went up, so augmentation helps generalisation.
-->

---

<style scoped>
.cols { grid-template-columns: 1.15fr 1fr; gap: 18px; margin-top: 14px; }
table { font-size: 20px; width: 100%; }
th { padding: 9px 6px; font-size: 17px; white-space: nowrap; }
td:first-child { white-space: nowrap; }
td { padding: 10px 8px; }
.muted { margin-top: 12px; }
</style>

# Run 7 leads on four of five benchmarks
## Run 7 vs Run 6, sliding windows: +1.17 A-150, +1.78 PC-59

<div class="cols">
<div>

| mIoU (%) | A-150 | PC-459 | PC-59 | PAS-20 | PAS-20b |
|---|---:|---:|---:|---:|---:|
| Run 6 / single | 34.18 | 17.36 | 58.53 | **97.08** | 79.77 |
| Run 6 / sliding | 35.04 | 17.95 | 59.29 | 96.67 | 79.68 |
| Run 7 / single | 34.79 | 17.72 | 59.99 | 96.47 | 79.78 |
| Run 7 / sliding | **36.21** | **18.10** | **61.07** | 96.42 | **79.99** |
| CAT-Seg / re-eval¹ | 37.79 | 23.76 | 61.93 | 96.97 | 82.45 |
| ESC-Net / published | 41.80 | 27.00 | 65.60 | 98.30 | 86.30 |

<p class="muted">Bold marks our best results. ¹ Released CAT-Seg ViT-L weights, original sliding-window code, on our data.</p>

<div class="callout warn"><b>Evaluation check:</b> released CAT-Seg weights match their paper within 0.11 on 4/5 benchmarks, but <b>PC-59 is 1.1–1.4 low</b>, which points to our label conversion</div>

</div>
<div>

![](../figures/slides/gap_share.png)

</div>
</div>

<!--
TIME: 50 seconds
Run seven’s completed sliding-window evaluation reaches 36.21 on A-150, 18.10 on PC-459, 61.07 on PC-59, 96.42 on PAS-20, and 79.99 on PAS-20b. These are our strongest recorded scores on four of the five benchmarks. Compared with Run six’s sliding windows, the gains are 1.17, 0.15, and 1.78 points on the three contextual datasets, and 0.31 on PAS-20b. PAS-20 decreases by 0.25, and Run six’s single-pass score of 97.08 remains our best there. We still fall below published ESC-Net. CAT-Seg re-evaluation reveals a PC-59 discrepancy, so we interpret that remaining gap cautiously.
Sources: docs/RESULTS.md at 2d30f3b; final Run 7 sliding-window PC-459, PAS-20 and PAS-20b scores supplied by the user in chat.
-->

---

# Ablations: what helps, and does SAM?

## ViT-B/16 · 20k iterations · one seed (grey band ≈ ±0.5 noise)

<div class="cols">
<div>

![](../figures/ablations_b16.png)

</div>
<div>

![](../figures/slides/sam_check.png)

</div>
</div>

<div class="cols" style="gap: 14px;">
<div class="callout">Most changes are within noise and benchmark-dependent. <b>P (skip upsampling)</b> stood out (+0.89 A-150) and <b>transferred to ViT-L</b>: Run 6 = +0.83 over Run 5</div>
<div class="callout warn"><b>Pretrained SAM ≈ random SAM</b> in our model (paper: +13.4). Only per-class guidance (L, now in <b>Run 7</b>) relies on SAM. Likely cause: just <b>~12% of classes get a prompt</b></div>
</div>

<!--
[~40 s]
To test ideas cheaply, we ran short ViT-Base ablations. On the left, most changes sit inside the noise band and help one benchmark but not the other. Skip upsampling, P, stood out, and when we scaled it up as Run 6 it gave the same gain at full size, so the small experiments do predict.
On the right is ESC-Net's central claim, that SAM helps. Swapping pretrained SAM for random weights changes almost nothing, where the paper reports 13 points. Skipping SAM at test time also changes nothing, except in model L, where each class gets its own SAM feature, which is why we put L into Run 7. Our best explanation: only about 12 percent of classes receive any prompt, so SAM has little to refine.
-->

---

# Qualitative results on A-150
## Run 7 reduces fragmentation in these examples

<div style="text-align: center;">

![h:500](../figures/qualitative_a150_run7.png)

</div>

<p class="muted">Cluttered objects remain difficult. Raw CLIP precedes both ESC blocks and the decoder.</p>

<!--
TIME: 40 seconds
These are the updated Run seven examples. The rows show the input, ground truth, raw CLIP correlation prediction, and final segmentation from the same checkpoint. The final masks are less fragmented and better reflect the large regions in these scenes. The last example still contains spurious regions around the tables and misses small objects. The thin table legs are black in the ground truth, so those pixels are ignored in evaluation. This comparison illustrates the complete refinement pathway: the raw CLIP prediction precedes both the ESC blocks and decoder, so it does not isolate SAM’s contribution.
Sources: user-supplied qualitative_a150_run7.png and DL_Report (2).pdf, Figure 3.
-->

---

<!-- _class: title -->

<style scoped>
h1 { font-size: 40px !important; margin-bottom: 6px; }
h2 { color: #9fd3d8; margin-bottom: 18px; }
table { font-size: 22px; width: 100%; }
th { background: #0e7f88; color: white; padding: 8px 12px; border-color: #2c4a66; }
td { background: #132b42; color: white; padding: 9px 12px; border-color: #2c4a66; }
td:first-child { font-weight: 700; color: #9fd3d8; }
table + p { margin-top: 18px; }
</style>

# Conclusion

## Progress toward reproducing ESC-Net, but a substantial gap remains

| What we found | Evidence |
|---|---|
| Learned skip upsampling helps on all five benchmarks | Run 6 vs Run 5, single pass: +0.20 to +0.83 |
| Augmentation + per-class SAM features | Run 7 gives our best A-150 (36.21) and PC-59 (61.07) |
| Other modifications | Mixed effects across benchmarks |
| Gap to published ESC-Net | 5.6 on A-150 and 8.9 on PC-459 (sliding window) |

We reimplemented ESC-Net's main components and evaluated seven training configurations on five benchmarks, documenting the practical choices involved in connecting CLIP, SAM and the segmentation decoder.

<p class="small">Thank you. Questions?</p>

<!--
TIME: 30 seconds
To conclude: we reimplemented ESC-Net's main components and evaluated seven training configurations on five benchmarks. The results show progress toward reproducing ESC-Net, although a substantial gap to the published performance remains. Learned skip upsampling raised single-pass scores on all five benchmarks over Run 5, by up to 0.83 points. Adding CAT-Seg augmentation and per-class SAM features in Run 7 gave our best A-150 and PC-59 results, while other modifications had mixed effects across benchmarks. Overall, our study documents the practical choices involved in connecting CLIP, SAM and the segmentation decoder. Thank you.
Source: report Conclusion; docs/RESULTS.md (Run 6 vs Run 5 single pass: +0.83, +0.44, +0.61, +0.20, +0.82).
-->
