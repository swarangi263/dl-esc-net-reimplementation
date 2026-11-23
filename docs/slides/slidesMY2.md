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

Jain Tejasvita, Priyanka Srinivas,
Tirumala Ananya Anil, Satpute Swarangi Sandeep

<p class="small">AI6103 Deep Learning &amp; Applications<br>Nanyang Technological University</p>

<!--
TIME: 10 seconds
We reimplemented ESC-Net, from Effective SAM Combination for Open-Vocabulary Semantic Segmentation. We will cover the model, our seven training runs, and what the results tell us about reproducing the paper.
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
TIME: 25 seconds
The task: give the model an image and any list of class names, and it labels every pixel. We train on COCO-Stuff and test zero-shot on five benchmarks. CLIP links words to image features, but its maps are coarse. SAM produces sharp masks from prompts, but cannot name a class. ESC-Net connects them by turning CLIP's image–text correlations into prompts for SAM.
-->

---

# The ESC-Net implementation

<div class="full">

![w:1150](../figures/escnet_architecture.png)

</div>

<span class="chip clip">CLIP image/text</span><span class="arrow">→</span><span class="chip clip">cosine correlation</span><span class="arrow">→</span><span class="chip new">PPG: k-means, ≤5 points + masks / class</span><span class="arrow">→</span><span class="chip sam">SAM two-way blocks</span><span class="arrow">→</span><span class="chip new">VLF: Swin + language attn</span><span class="arrow">→</span><span class="chip new">U-Net decoder</span>

<span class="muted">■ blue = pretrained CLIP · ■ orange = pretrained SAM · ■ teal = new layers we built and trained · repeated ×4 with a residual correlation update</span>
<p class="muted">No SAM image encoder. Run 7 uses per-class SAM guidance in VLF and retains the class mean between blocks. Mean fusion is not generally equivalent to the paper's concatenation.</p>

<!--
TIME: 45 seconds
CLIP produces image and text features, and their cosine similarity gives one correlation map per class. The pseudo prompt generator thresholds and clusters each map into up to five points and masks. SAM's prompt encoder and two-way transformer use these prompts to refine the image features; SAM's image encoder is never run. Vision–language fusion then combines the refined features with the correlations and the text. Four ESC blocks repeat this, each updating the correlation, and a decoder with CLIP skip connections predicts the masks.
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
TIME: 25 seconds
The paper leaves many details open. The main one: it fuses the per-class SAM features by concatenation, which does not handle a variable number of classes, so we average them instead. That is an adaptation, not an exact reproduction of the paper's equation. We initialize four blocks from SAM's two layers as 0, 1, 0, 1, and where the paper points to CAT-Seg, we follow CAT-Seg's code.
-->

---

<style scoped>
.cols { grid-template-columns: 1.55fr 1fr; gap: 18px; }
table { font-size: 19px; width: 100%; }
td { padding: 6px 10px; }
.callout { font-size: 18px; }
</style>

# Seven full training runs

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

<div class="callout">Run 4 changed four settings at once. In ViT-B ablations, adding <b>dense CLIP</b> (D→G) gave <b>+2.8 A-150</b>.</div>

</div>
</div>

<!--
TIME: 40 seconds
We trained seven full ViT-Large models. Runs 1 to 3 explored the prompt softmax and the CLIP resolution, and all landed around 28 on A-150. Run 4 was the big step, about plus 5 points, but it changed four settings at once: dense CLIP features, pre-norm fusion, Q/V-only tuning and a narrower fusion width. So the gain supports the combination, not any single change. Run 5, with raw vision features, was roughly neutral. Run 6 added learned skip upsampling and improved all five single-pass scores. Run 7 added CAT-Seg's training augmentation and per-class SAM features, reaching 36.2 on A-150 with sliding windows.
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
TIME: 40 seconds
With sliding windows, Run 7 reaches 36.21 on A-150 and 61.07 on PC-59, 1.2 and 1.8 points above Run 6. It is our best on four of five benchmarks; on PAS-20, Run 6's single-pass 97.08 remains best. We are still below published ESC-Net, by about 5.6 points on A-150. As a check, we re-evaluated CAT-Seg's released weights: four benchmarks match its paper within 0.11, but PC-59 is 1.1 to 1.4 points low. That points to our PC-59 label conversion, though the cause is not confirmed, so we read that gap cautiously.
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
<div class="callout">Most changes are within noise and benchmark-dependent. <b>P (skip upsampling)</b>: <b>+0.62 A-150</b> over its parent O; at full scale, Run 6 = <b>+0.83</b> over Run 5</div>
<div class="callout warn">Randomizing SAM blocks + prompt encoder (K): <b>26.08 → 25.99</b> A-150, which does not isolate pretraining. Bypassing SAM at test time only hurts per-class guidance (L, used in <b>Run 7</b>): <b>−1.33</b>.</div>
</div>

<!--
TIME: 45 seconds
Our ViT-Base ablations are single runs, with run-to-run noise of about plus or minus 0.5. Most changes fall within that, and the ones that help A-150 — per-class SAM guidance, raw vision input and skip upsampling — slightly lower PC-459. Skip upsampling gave plus 0.62 on A-150 over its parent, and at full scale Run 6 also improved over Run 5. On the right is SAM. Randomizing the SAM blocks and prompt encoder changed A-150 by only 0.09, but that test does not isolate pretraining. Bypassing SAM at test time barely matters, except with per-class guidance, which drops 1.33 points. So SAM's measured contribution depends on how its features are used.
-->

---

# Qualitative results on A-150
## Run 7 reduces fragmentation in these examples

<div style="text-align: center;">

![h:500](../figures/qualitative_a150_run7.png)

</div>

<p class="muted">Cluttered objects remain difficult. Raw CLIP precedes both ESC blocks and the decoder.</p>

<!--
TIME: 20 seconds
These Run 7 examples show the input, ground truth, the raw CLIP correlation and our final prediction from the same checkpoint. The final masks are much less fragmented and follow the scene layout. The last example shows a remaining failure: spurious fragments around the tables and missed small objects.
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
| Learned skip upsampling improved all five single-pass scores | Run 6 vs Run 5, single pass: +0.20 to +0.83 |
| Augmentation + per-class SAM features | Run 7 gives our best for 4/5 benchmarks |
| Gap to published ESC-Net | 5.6 on A-150 and 8.9 on PC-459 (sliding window) |

We reimplemented ESC-Net's main components and evaluated seven training configurations on five benchmarks, documenting the practical choices involved in connecting CLIP, SAM and the segmentation decoder.

<p class="small">Thank you.</p>

<!--
TIME: 20 seconds
To conclude: we reimplemented ESC-Net's main components and evaluated seven configurations on five benchmarks. Learned skip upsampling improved all five single-pass scores, and Run 7 gives our best results on four of five benchmarks. A substantial gap to the published model remains. Thank you.
Source: report Conclusion; docs/RESULTS.md (Run 6 vs Run 5 single pass: +0.83, +0.44, +0.61, +0.20, +0.82).
-->
