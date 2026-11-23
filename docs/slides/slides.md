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
## Category names in, a label for every pixel out

<div style="text-align:center">

![w:1080](../figures/slides/task.png)

</div>

<div class="cols" style="grid-template-columns: 1fr 1fr 1.2fr; gap:16px">
<div class="card"><h3>CLIP: category meaning</h3><p>Matches patches to words, but the maps are coarse.</p></div>
<div class="card"><h3>SAM: spatial guidance</h3><p>Uses prompts, but does not assign arbitrary class names.</p></div>
<div class="card"><h3>ESC-Net combines them</h3><p>CLIP maps generate pseudo prompts for SAM decoder blocks.</p></div>
</div>

<!--
TIME: 30 seconds
The task is simple to state: give the model an image and a list of category names, and it labels every pixel. The vocabulary can change at test time. We train on COCO-Stuff and evaluate on five target benchmarks without further fine-tuning. CLIP connects patches to words, but its maps can be coarse. SAM provides prompt-guided spatial refinement. ESC-Net generates those prompts from CLIP correlations, without running SAM’s image encoder.
Sources: docs/RESULTS.md; final Run 7 scores supplied by the team; presentation layout and narration adapted from the supplied reference slides 2, 3, 5, 6, and 8.
-->

---

# Our pipeline: four ESC blocks on CLIP features

<div class="full">

![w:1140](../figures/escnet_architecture.png)

</div>

<span class="chip clip">CLIP image/text</span> → <span class="chip clip">Cosine correlation</span> → <span class="chip new">PPG points and masks</span> → <span class="chip sam">SAM blocks</span> → <span class="chip new">VLF</span> → <span class="chip new">Decoder</span>

<p class="muted">No SAM image encoder. Run 7 uses per-class SAM guidance in VLF and retains the class mean between blocks. Mean fusion is not generally equivalent to the paper's concatenation.</p>

<!--
TIME: 50 seconds
Here is our implementation. CLIP encodes the image and class names, and their cosine similarity gives one map per class. In each ESC block, the pseudo prompt generator thresholds these maps and runs k-means to obtain up to five points and region masks per class. Pretrained SAM decoder blocks refine the image features. VLF then combines spatial attention with language guidance. A residual correlation update links four ESC blocks, and a decoder with CLIP skips produces the masks. Run seven supplies each class’s SAM feature to VLF, while retaining the class mean between blocks. This is an adaptation of the paper’s concatenation step.
Sources: docs/RESULTS.md; final Run 7 scores supplied by the team; presentation layout and narration adapted from the supplied reference slides 2, 3, 5, 6, and 8.
-->

---

# Seven full training runs
## COCO-Stuff, ViT-L/14, 80k budget, batch four, NSCC A100

<div class="cols" style="grid-template-columns:1fr 1.1fr;gap:24px">
<div>

![w:540](data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI4NTAiIGhlaWdodD0iNzIwIiB2aWV3Qm94PSIwIDAgODUwIDcyMCI+PHJlY3Qgd2lkdGg9IjEwMCUiIGhlaWdodD0iMTAwJSIgZmlsbD0id2hpdGUiLz48dGV4dCB4PSIyMCIgeT0iMzAiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyNSIgZm9udC13ZWlnaHQ9ImJvbGQiIGZpbGw9IiMxMzJiNDIiPkEtMTUwIG1Jb1UgKCUpPC90ZXh0PjxyZWN0IHg9IjIwIiB5PSI0OCIgd2lkdGg9IjE2IiBoZWlnaHQ9IjE2IiBmaWxsPSIjMDg3ZjhjIi8+PHRleHQgeD0iNDUiIHk9IjYyIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjAiIGZpbGw9IiMxMzJiNDIiPlNpbmdsZSBwYXNzPC90ZXh0PjxyZWN0IHg9IjI5MCIgeT0iNDgiIHdpZHRoPSIxNiIgaGVpZ2h0PSIxNiIgZmlsbD0iIzEzMmI0MiIvPjx0ZXh0IHg9IjMxNSIgeT0iNjIiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMCIgZmlsbD0iIzEzMmI0MiI+U2xpZGluZyB3aW5kb3c8L3RleHQ+PHBhdGggZD0iTTE1NS4wIDg1IFY2ODAiIHN0cm9rZT0iI2UwZTZlYiIvPjx0ZXh0IHg9IjE1NS4wIiB5PSI3MDgiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIxOCIgZmlsbD0iIzUyNjQ3NSI+MDwvdGV4dD48cGF0aCBkPSJNMjk1LjAgODUgVjY4MCIgc3Ryb2tlPSIjZTBlNmViIi8+PHRleHQgeD0iMjk1LjAiIHk9IjcwOCIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjE4IiBmaWxsPSIjNTI2NDc1Ij4xMS4yNTwvdGV4dD48cGF0aCBkPSJNNDM1LjAgODUgVjY4MCIgc3Ryb2tlPSIjZTBlNmViIi8+PHRleHQgeD0iNDM1LjAiIHk9IjcwOCIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjE4IiBmaWxsPSIjNTI2NDc1Ij4yMi41PC90ZXh0PjxwYXRoIGQ9Ik01NzUuMCA4NSBWNjgwIiBzdHJva2U9IiNlMGU2ZWIiLz48dGV4dCB4PSI1NzUuMCIgeT0iNzA4IiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMTgiIGZpbGw9IiM1MjY0NzUiPjMzLjc1PC90ZXh0PjxwYXRoIGQ9Ik03MTUuMCA4NSBWNjgwIiBzdHJva2U9IiNlMGU2ZWIiLz48dGV4dCB4PSI3MTUuMCIgeT0iNzA4IiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMTgiIGZpbGw9IiM1MjY0NzUiPjQ1PC90ZXh0Pjx0ZXh0IHg9IjE0MCIgeT0iMTIxIiB0ZXh0LWFuY2hvcj0iZW5kIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjIiIGZpbGw9IiMxMzJiNDIiPlJ1biAxPC90ZXh0PjxyZWN0IHg9IjE1NSIgeT0iMTAyIiB3aWR0aD0iMzUxLjA1Nzc3Nzc3Nzc3NzgiIGhlaWdodD0iMjEiIGZpbGw9IiMwODdmOGMiLz48dGV4dCB4PSI1MTYuMDU3Nzc3Nzc3Nzc3OCIgeT0iMTIwIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjAiIGZpbGw9IiMxMzJiNDIiPjI4LjIxPC90ZXh0PjxyZWN0IHg9IjE1NSIgeT0iMTI5IiB3aWR0aD0iMzYyLjg4IiBoZWlnaHQ9IjIxIiBmaWxsPSIjMTMyYjQyIi8+PHRleHQgeD0iNTI3Ljg4IiB5PSIxNDciIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMCIgZmlsbD0iIzEzMmI0MiI+MjkuMTY8L3RleHQ+PHRleHQgeD0iMTQwIiB5PSIyMDYiIHRleHQtYW5jaG9yPSJlbmQiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMiIgZmlsbD0iIzEzMmI0MiI+UnVuIDI8L3RleHQ+PHJlY3QgeD0iMTU1IiB5PSIxODciIHdpZHRoPSIzNDIuNTk1NTU1NTU1NTU1NTYiIGhlaWdodD0iMjEiIGZpbGw9IiMwODdmOGMiLz48dGV4dCB4PSI1MDcuNTk1NTU1NTU1NTU1NTYiIHk9IjIwNSIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIwIiBmaWxsPSIjMTMyYjQyIj4yNy41MzwvdGV4dD48dGV4dCB4PSIxNDAiIHk9IjI5MSIgdGV4dC1hbmNob3I9ImVuZCIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIyIiBmaWxsPSIjMTMyYjQyIj5SdW4gMzwvdGV4dD48cmVjdCB4PSIxNTUiIHk9IjI3MiIgd2lkdGg9IjM0OS44MTMzMzMzMzMzMzMzMyIgaGVpZ2h0PSIyMSIgZmlsbD0iIzA4N2Y4YyIvPjx0ZXh0IHg9IjUxNC44MTMzMzMzMzMzMzMzIiB5PSIyOTAiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMCIgZmlsbD0iIzEzMmI0MiI+MjguMTE8L3RleHQ+PHRleHQgeD0iMTQwIiB5PSIzNzYiIHRleHQtYW5jaG9yPSJlbmQiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMiIgZmlsbD0iIzEzMmI0MiI+UnVuIDQ8L3RleHQ+PHJlY3QgeD0iMTU1IiB5PSIzNTciIHdpZHRoPSI0MTMuOTAyMjIyMjIyMjIyMiIgaGVpZ2h0PSIyMSIgZmlsbD0iIzA4N2Y4YyIvPjx0ZXh0IHg9IjU3OC45MDIyMjIyMjIyMjIyIiB5PSIzNzUiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMCIgZmlsbD0iIzEzMmI0MiI+MzMuMjY8L3RleHQ+PHJlY3QgeD0iMTU1IiB5PSIzODQiIHdpZHRoPSI0MjUuOTczMzMzMzMzMzMzMyIgaGVpZ2h0PSIyMSIgZmlsbD0iIzEzMmI0MiIvPjx0ZXh0IHg9IjU5MC45NzMzMzMzMzMzMzM0IiB5PSI0MDIiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMCIgZmlsbD0iIzEzMmI0MiI+MzQuMjM8L3RleHQ+PHRleHQgeD0iMTQwIiB5PSI0NjEiIHRleHQtYW5jaG9yPSJlbmQiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMiIgZmlsbD0iIzEzMmI0MiI+UnVuIDU8L3RleHQ+PHJlY3QgeD0iMTU1IiB5PSI0NDIiIHdpZHRoPSI0MTUuMDIyMjIyMjIyMjIyMjQiIGhlaWdodD0iMjEiIGZpbGw9IiMwODdmOGMiLz48dGV4dCB4PSI1ODAuMDIyMjIyMjIyMjIyMiIgeT0iNDYwIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjAiIGZpbGw9IiMxMzJiNDIiPjMzLjM1PC90ZXh0Pjx0ZXh0IHg9IjE0MCIgeT0iNTQ2IiB0ZXh0LWFuY2hvcj0iZW5kIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjIiIGZpbGw9IiMxMzJiNDIiPlJ1biA2PC90ZXh0PjxyZWN0IHg9IjE1NSIgeT0iNTI3IiB3aWR0aD0iNDI1LjM1MTExMTExMTExMTEiIGhlaWdodD0iMjEiIGZpbGw9IiMwODdmOGMiLz48dGV4dCB4PSI1OTAuMzUxMTExMTExMTExMSIgeT0iNTQ1IiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjAiIGZpbGw9IiMxMzJiNDIiPjM0LjE4PC90ZXh0PjxyZWN0IHg9IjE1NSIgeT0iNTU0IiB3aWR0aD0iNDM2LjA1MzMzMzMzMzMzMzMiIGhlaWdodD0iMjEiIGZpbGw9IiMxMzJiNDIiLz48dGV4dCB4PSI2MDEuMDUzMzMzMzMzMzMzMyIgeT0iNTcyIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjAiIGZpbGw9IiMxMzJiNDIiPjM1LjA0PC90ZXh0Pjx0ZXh0IHg9IjE0MCIgeT0iNjMxIiB0ZXh0LWFuY2hvcj0iZW5kIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjIiIGZpbGw9IiMxMzJiNDIiPlJ1biA3PC90ZXh0PjxyZWN0IHg9IjE1NSIgeT0iNjEyIiB3aWR0aD0iNDMyLjk0MjIyMjIyMjIyMjIiIGhlaWdodD0iMjEiIGZpbGw9IiMwODdmOGMiLz48dGV4dCB4PSI1OTcuOTQyMjIyMjIyMjIyMiIgeT0iNjMwIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjAiIGZpbGw9IiMxMzJiNDIiPjM0Ljc5PC90ZXh0PjxyZWN0IHg9IjE1NSIgeT0iNjM5IiB3aWR0aD0iNDUwLjYxMzMzMzMzMzMzMzM0IiBoZWlnaHQ9IjIxIiBmaWxsPSIjMTMyYjQyIi8+PHRleHQgeD0iNjE1LjYxMzMzMzMzMzMzMzMiIHk9IjY1NyIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIwIiBmaWxsPSIjMTMyYjQyIj4zNi4yMTwvdGV4dD48L3N2Zz4=)

</div>
<div>

| Run | What changed |
|---|---|
| 1 | 224px CLIP, standard features, post-norm |
| 2 | Spatial softmax and gradient clipping |
| 3 | Native 336px CLIP, class softmax |
| 4 | **Dense features, pre-norm, Q/V, width 384** |
| 5 | Raw vision features |
| 6 | Learned decoder skip upsampling |
| 7 | **Augmentation and per-class SAM guidance** |

<div class="callout">Run 4 changes several settings together. Its gain supports the combined configuration.</div>
</div>
</div>

<!--
TIME: 40 seconds
We trained seven full ViT-Large configurations. The chart shows single-pass scores; the sliding-window results are listed separately. Runs one to three remain around 28 on A-150. Run four is the largest step, combining dense CLIP features, pre-norm fusion, Q/V-only tuning, and width 384. We cannot attribute that jump to one component. Run five retains raw vision magnitudes and gives mixed results. Run six adds learned skip upsampling. Run seven combines augmentation with per-class SAM guidance, reaching 36.21 with sliding windows. Its two changes are evaluated together.
Sources: docs/RESULTS.md; final Run 7 scores supplied by the team; presentation layout and narration adapted from the supplied reference slides 2, 3, 5, 6, and 8.
-->

---

# Run 7 leads on four of five benchmarks
## The largest remaining contextual gap is on PC-459

<div class="cols" style="grid-template-columns:1.2fr 1fr;gap:22px">
<div>

| mIoU (%) | A-150 | PC-459 | PC-59 | PAS-20 | PAS-20b |
|---|---:|---:|---:|---:|---:|
| R6, single | 34.18 | 17.36 | 58.53 | **97.08** | 79.77 |
| R6, sliding | 35.04 | 17.95 | 59.29 | 96.67 | 79.68 |
| R7, single | 34.79 | 17.72 | 59.99 | 96.47 | 79.78 |
| R7, sliding | **36.21** | **18.10** | **61.07** | 96.42 | **79.99** |
| CAT-Seg¹ | 37.79 | 23.76 | 61.93 | 96.97 | 82.45 |
| ESC-Net paper | 41.80 | 27.00 | 65.60 | 98.30 | 86.30 |

<div class="callout warn">CAT-Seg matches published scores within 0.11 on four benchmarks. PC-59 differs by 1.07–1.37 points; the cause is unconfirmed.</div>
</div>
<div>

![w:490](data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI4NTAiIGhlaWdodD0iNTUwIiB2aWV3Qm94PSIwIDAgODUwIDU1MCI+PHJlY3Qgd2lkdGg9IjEwMCUiIGhlaWdodD0iMTAwJSIgZmlsbD0id2hpdGUiLz48dGV4dCB4PSIyMCIgeT0iMzAiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyNSIgZm9udC13ZWlnaHQ9ImJvbGQiIGZpbGw9IiMxMzJiNDIiPlNjb3JlIGFzICUgb2YgcHVibGlzaGVkIEVTQy1OZXQ8L3RleHQ+PHJlY3QgeD0iMjAiIHk9IjQ4IiB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIGZpbGw9IiMwODdmOGMiLz48dGV4dCB4PSI0NSIgeT0iNjIiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMCIgZmlsbD0iIzEzMmI0MiI+UnVuIDcsIHNsaWRpbmc8L3RleHQ+PHJlY3QgeD0iMjkwIiB5PSI0OCIgd2lkdGg9IjE2IiBoZWlnaHQ9IjE2IiBmaWxsPSIjNTI2NDc1Ii8+PHRleHQgeD0iMzE1IiB5PSI2MiIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIwIiBmaWxsPSIjMTMyYjQyIj5DQVQtU2VnIHJlLWV2YWx1YXRlZDwvdGV4dD48cGF0aCBkPSJNMTU1LjAgODUgVjUxMCIgc3Ryb2tlPSIjZTBlNmViIi8+PHRleHQgeD0iMTU1LjAiIHk9IjUzOCIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjE4IiBmaWxsPSIjNTI2NDc1Ij4wJTwvdGV4dD48cGF0aCBkPSJNMjk1LjAgODUgVjUxMCIgc3Ryb2tlPSIjZTBlNmViIi8+PHRleHQgeD0iMjk1LjAiIHk9IjUzOCIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjE4IiBmaWxsPSIjNTI2NDc1Ij4yNi4yNSU8L3RleHQ+PHBhdGggZD0iTTQzNS4wIDg1IFY1MTAiIHN0cm9rZT0iI2UwZTZlYiIvPjx0ZXh0IHg9IjQzNS4wIiB5PSI1MzgiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIxOCIgZmlsbD0iIzUyNjQ3NSI+NTIuNSU8L3RleHQ+PHBhdGggZD0iTTU3NS4wIDg1IFY1MTAiIHN0cm9rZT0iI2UwZTZlYiIvPjx0ZXh0IHg9IjU3NS4wIiB5PSI1MzgiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIxOCIgZmlsbD0iIzUyNjQ3NSI+NzguNzUlPC90ZXh0PjxwYXRoIGQ9Ik03MTUuMCA4NSBWNTEwIiBzdHJva2U9IiNlMGU2ZWIiLz48dGV4dCB4PSI3MTUuMCIgeT0iNTM4IiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMTgiIGZpbGw9IiM1MjY0NzUiPjEwNSU8L3RleHQ+PHRleHQgeD0iMTQwIiB5PSIxMjEiIHRleHQtYW5jaG9yPSJlbmQiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMiIgZmlsbD0iIzEzMmI0MiI+QS0xNTA8L3RleHQ+PHJlY3QgeD0iMTU1IiB5PSIxMDIiIHdpZHRoPSI0NjIuMDA5NTY5Mzc3OTkwNTQiIGhlaWdodD0iMjEiIGZpbGw9IiMwODdmOGMiLz48dGV4dCB4PSI2MjcuMDA5NTY5Mzc3OTkwNiIgeT0iMTIwIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjAiIGZpbGw9IiMxMzJiNDIiPjg2LjYzPC90ZXh0PjxyZWN0IHg9IjE1NSIgeT0iMTI5IiB3aWR0aD0iNDgyLjE2OTA1OTAxMTE2NDMiIGhlaWdodD0iMjEiIGZpbGw9IiM1MjY0NzUiLz48dGV4dCB4PSI2NDcuMTY5MDU5MDExMTY0MyIgeT0iMTQ3IiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjAiIGZpbGw9IiMxMzJiNDIiPjkwLjQxPC90ZXh0Pjx0ZXh0IHg9IjE0MCIgeT0iMjA2IiB0ZXh0LWFuY2hvcj0iZW5kIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjIiIGZpbGw9IiMxMzJiNDIiPlBDLTQ1OTwvdGV4dD48cmVjdCB4PSIxNTUiIHk9IjE4NyIgd2lkdGg9IjM1Ny41MzA4NjQxOTc1MzA4MyIgaGVpZ2h0PSIyMSIgZmlsbD0iIzA4N2Y4YyIvPjx0ZXh0IHg9IjUyMi41MzA4NjQxOTc1MzA4IiB5PSIyMDUiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMCIgZmlsbD0iIzEzMmI0MiI+NjcuMDQ8L3RleHQ+PHJlY3QgeD0iMTU1IiB5PSIyMTQiIHdpZHRoPSI0NjkuMzMzMzMzMzMzMzMzMzciIGhlaWdodD0iMjEiIGZpbGw9IiM1MjY0NzUiLz48dGV4dCB4PSI2MzQuMzMzMzMzMzMzMzMzNCIgeT0iMjMyIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjAiIGZpbGw9IiMxMzJiNDIiPjg4LjAwPC90ZXh0Pjx0ZXh0IHg9IjE0MCIgeT0iMjkxIiB0ZXh0LWFuY2hvcj0iZW5kIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjIiIGZpbGw9IiMxMzJiNDIiPlBDLTU5PC90ZXh0PjxyZWN0IHg9IjE1NSIgeT0iMjcyIiB3aWR0aD0iNDk2LjUwNDA2NTA0MDY1MDQ2IiBoZWlnaHQ9IjIxIiBmaWxsPSIjMDg3ZjhjIi8+PHRleHQgeD0iNjYxLjUwNDA2NTA0MDY1MDQiIHk9IjI5MCIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIwIiBmaWxsPSIjMTMyYjQyIj45My4wOTwvdGV4dD48cmVjdCB4PSIxNTUiIHk9IjI5OSIgd2lkdGg9IjUwMy40OTU5MzQ5NTkzNDk2IiBoZWlnaHQ9IjIxIiBmaWxsPSIjNTI2NDc1Ii8+PHRleHQgeD0iNjY4LjQ5NTkzNDk1OTM0OTYiIHk9IjMxNyIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIwIiBmaWxsPSIjMTMyYjQyIj45NC40MTwvdGV4dD48dGV4dCB4PSIxNDAiIHk9IjM3NiIgdGV4dC1hbmNob3I9ImVuZCIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIyIiBmaWxsPSIjMTMyYjQyIj5QQVMtMjA8L3RleHQ+PHJlY3QgeD0iMTU1IiB5PSIzNTciIHdpZHRoPSI1MjMuMTMzMjY1NTEzNzMzNSIgaGVpZ2h0PSIyMSIgZmlsbD0iIzA4N2Y4YyIvPjx0ZXh0IHg9IjY4OC4xMzMyNjU1MTM3MzM1IiB5PSIzNzUiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMCIgZmlsbD0iIzEzMmI0MiI+OTguMDk8L3RleHQ+PHJlY3QgeD0iMTU1IiB5PSIzODQiIHdpZHRoPSI1MjYuMTE3MzI3OTA3NzY1NSIgaGVpZ2h0PSIyMSIgZmlsbD0iIzUyNjQ3NSIvPjx0ZXh0IHg9IjY5MS4xMTczMjc5MDc3NjU1IiB5PSI0MDIiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMCIgZmlsbD0iIzEzMmI0MiI+OTguNjU8L3RleHQ+PHRleHQgeD0iMTQwIiB5PSI0NjEiIHRleHQtYW5jaG9yPSJlbmQiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMiIgZmlsbD0iIzEzMmI0MiI+UEFTLTIwYjwvdGV4dD48cmVjdCB4PSIxNTUiIHk9IjQ0MiIgd2lkdGg9IjQ5NC4zMzc1ODIwNzgwMjI0IiBoZWlnaHQ9IjIxIiBmaWxsPSIjMDg3ZjhjIi8+PHRleHQgeD0iNjU5LjMzNzU4MjA3ODAyMjUiIHk9IjQ2MCIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIwIiBmaWxsPSIjMTMyYjQyIj45Mi42OTwvdGV4dD48cmVjdCB4PSIxNTUiIHk9IjQ2OSIgd2lkdGg9IjUwOS41NDAzNjMwNzQ1NDYyIiBoZWlnaHQ9IjIxIiBmaWxsPSIjNTI2NDc1Ii8+PHRleHQgeD0iNjc0LjU0MDM2MzA3NDU0NjEiIHk9IjQ4NyIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIwIiBmaWxsPSIjMTMyYjQyIj45NS41NDwvdGV4dD48L3N2Zz4=)

</div>
</div>

<p class="muted">Bold: our best results. ¹ Released ViT-L weights, original sliding-window code on our data. The chart uses sliding-window scores consistently.</p>

<!--
TIME: 50 seconds
Run seven gives our strongest scores on four benchmarks. The table keeps inference modes separate, while the chart compares sliding-window results as a percentage of published ESC-Net. Run seven reaches about 98 percent of the paper’s PAS-20 score, but only 67 percent on PC-459. These datasets differ in more than vocabulary size, so this does not prove vocabulary size causes the gap. CAT-Seg remains ahead. We also re-evaluated its released weights: four benchmarks closely match publication, while PC-59 differs by over one point. The cause is unresolved, and we apply no numerical correction.
Sources: docs/RESULTS.md; final Run 7 scores supplied by the team; presentation layout and narration adapted from the supplied reference slides 2, 3, 5, 6, and 8.
-->

---

# Ablations: what helps, and how does SAM contribute?
## ViT-B/16, nominal 20k budget, individual-run measurements

<div class="cols" style="grid-template-columns:1.2fr 1fr;gap:20px">
<div>

![w:620](../figures/ablations_b16.png)

</div>
<div>

![w:470](data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI4NTAiIGhlaWdodD0iMzgwIiB2aWV3Qm94PSIwIDAgODUwIDM4MCI+PHJlY3Qgd2lkdGg9IjEwMCUiIGhlaWdodD0iMTAwJSIgZmlsbD0id2hpdGUiLz48dGV4dCB4PSIyMCIgeT0iMzAiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyNSIgZm9udC13ZWlnaHQ9ImJvbGQiIGZpbGw9IiMxMzJiNDIiPkEtMTUwIG1Jb1U6IGV2YWx1YXRpb24tb25seSBTQU0gYnlwYXNzPC90ZXh0PjxyZWN0IHg9IjIwIiB5PSI0OCIgd2lkdGg9IjE2IiBoZWlnaHQ9IjE2IiBmaWxsPSIjMDg3ZjhjIi8+PHRleHQgeD0iNDUiIHk9IjYyIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjAiIGZpbGw9IiMxMzJiNDIiPk5vcm1hbCBpbmZlcmVuY2U8L3RleHQ+PHJlY3QgeD0iMjkwIiB5PSI0OCIgd2lkdGg9IjE2IiBoZWlnaHQ9IjE2IiBmaWxsPSIjYzI1NTJmIi8+PHRleHQgeD0iMzE1IiB5PSI2MiIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIwIiBmaWxsPSIjMTMyYjQyIj5TQU0gYnlwYXNzZWQ8L3RleHQ+PHBhdGggZD0iTTE1NS4wIDg1IFYzNDAiIHN0cm9rZT0iI2UwZTZlYiIvPjx0ZXh0IHg9IjE1NS4wIiB5PSIzNjgiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIxOCIgZmlsbD0iIzUyNjQ3NSI+MDwvdGV4dD48cGF0aCBkPSJNMjk1LjAgODUgVjM0MCIgc3Ryb2tlPSIjZTBlNmViIi8+PHRleHQgeD0iMjk1LjAiIHk9IjM2OCIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjE4IiBmaWxsPSIjNTI2NDc1Ij43LjU8L3RleHQ+PHBhdGggZD0iTTQzNS4wIDg1IFYzNDAiIHN0cm9rZT0iI2UwZTZlYiIvPjx0ZXh0IHg9IjQzNS4wIiB5PSIzNjgiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIxOCIgZmlsbD0iIzUyNjQ3NSI+MTU8L3RleHQ+PHBhdGggZD0iTTU3NS4wIDg1IFYzNDAiIHN0cm9rZT0iI2UwZTZlYiIvPjx0ZXh0IHg9IjU3NS4wIiB5PSIzNjgiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIxOCIgZmlsbD0iIzUyNjQ3NSI+MjIuNTwvdGV4dD48cGF0aCBkPSJNNzE1LjAgODUgVjM0MCIgc3Ryb2tlPSIjZTBlNmViIi8+PHRleHQgeD0iNzE1LjAiIHk9IjM2OCIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjE4IiBmaWxsPSIjNTI2NDc1Ij4zMDwvdGV4dD48dGV4dCB4PSIxNDAiIHk9IjEyMSIgdGV4dC1hbmNob3I9ImVuZCIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIyIiBmaWxsPSIjMTMyYjQyIj5TcGF0aWFsIHNvZnRtYXg8L3RleHQ+PHJlY3QgeD0iMTU1IiB5PSIxMDIiIHdpZHRoPSI0ODcuNTczMzMzMzMzMzMzNCIgaGVpZ2h0PSIyMSIgZmlsbD0iIzA4N2Y4YyIvPjx0ZXh0IHg9IjY1Mi41NzMzMzMzMzMzMzM0IiB5PSIxMjAiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMCIgZmlsbD0iIzEzMmI0MiI+MjYuMTI8L3RleHQ+PHJlY3QgeD0iMTU1IiB5PSIxMjkiIHdpZHRoPSI0ODkuMDY2NjY2NjY2NjY2NjYiIGhlaWdodD0iMjEiIGZpbGw9IiNjMjU1MmYiLz48dGV4dCB4PSI2NTQuMDY2NjY2NjY2NjY2NiIgeT0iMTQ3IiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjAiIGZpbGw9IiMxMzJiNDIiPjI2LjIwPC90ZXh0Pjx0ZXh0IHg9IjE0MCIgeT0iMjA2IiB0ZXh0LWFuY2hvcj0iZW5kIiBmb250LWZhbWlseT0iQXJpYWwiIGZvbnQtc2l6ZT0iMjIiIGZpbGw9IiMxMzJiNDIiPlBlci1jbGFzcyBWTEY8L3RleHQ+PHJlY3QgeD0iMTU1IiB5PSIxODciIHdpZHRoPSI0OTQuNDc5OTk5OTk5OTk5OTYiIGhlaWdodD0iMjEiIGZpbGw9IiMwODdmOGMiLz48dGV4dCB4PSI2NTkuNDgiIHk9IjIwNSIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIwIiBmaWxsPSIjMTMyYjQyIj4yNi40OTwvdGV4dD48cmVjdCB4PSIxNTUiIHk9IjIxNCIgd2lkdGg9IjQ2OS42NTMzMzMzMzMzMzMzIiBoZWlnaHQ9IjIxIiBmaWxsPSIjYzI1NTJmIi8+PHRleHQgeD0iNjM0LjY1MzMzMzMzMzMzMzMiIHk9IjIzMiIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIwIiBmaWxsPSIjMTMyYjQyIj4yNS4xNjwvdGV4dD48dGV4dCB4PSIxNDAiIHk9IjI5MSIgdGV4dC1hbmNob3I9ImVuZCIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIyIiBmaWxsPSIjMTMyYjQyIj5SYXcgdmlzaW9uPC90ZXh0PjxyZWN0IHg9IjE1NSIgeT0iMjcyIiB3aWR0aD0iNDkxLjg2NjY2NjY2NjY2NjczIiBoZWlnaHQ9IjIxIiBmaWxsPSIjMDg3ZjhjIi8+PHRleHQgeD0iNjU2Ljg2NjY2NjY2NjY2NjgiIHk9IjI5MCIgZm9udC1mYW1pbHk9IkFyaWFsIiBmb250LXNpemU9IjIwIiBmaWxsPSIjMTMyYjQyIj4yNi4zNTwvdGV4dD48cmVjdCB4PSIxNTUiIHk9IjI5OSIgd2lkdGg9IjQ4OS42MjY2NjY2NjY2NjY2NyIgaGVpZ2h0PSIyMSIgZmlsbD0iI2MyNTUyZiIvPjx0ZXh0IHg9IjY1NC42MjY2NjY2NjY2NjY3IiB5PSIzMTciIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIyMCIgZmlsbD0iIzEzMmI0MiI+MjYuMjM8L3RleHQ+PC9zdmc+)

<p class="muted">Normal vs bypass A-150 changes: +0.08 spatial softmax, −1.33 per-class guidance, −0.12 raw vision.</p>
</div>
</div>

<div class="cols">
<div class="callout">Learned skips vs their parent: +0.62 A-150, −0.11 PC-459. At full scale, Run 6 gains +0.83 A-150 over Run 5.</div>
<div class="callout warn">Bypass tests do not replace separately trained no-SAM models. Random initialization changes both SAM blocks and the prompt encoder. No repeated-seed noise range is established.</div>
</div>

<!--
TIME: 45 seconds
Shorter ViT-Base experiments helped us choose modifications. The left plot shows benchmark-dependent changes, not confidence intervals. Learned skip upsampling improves A-150 relative to its raw-input parent, but slightly reduces PC-459. It also improves A-150 at full scale in Run six. The right chart asks a different question: what happens when we bypass SAM on the same trained checkpoint? The largest drop is 1.33 points with per-class guidance. Random initialization also changes the prompt encoder, so it does not isolate decoder pretraining. These are individual runs, without an established noise range or a separately trained no-SAM baseline.
Sources: docs/RESULTS.md; final Run 7 scores supplied by the team; presentation layout and narration adapted from the supplied reference slides 2, 3, 5, 6, and 8.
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
