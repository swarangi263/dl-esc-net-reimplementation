# ESC-Net speaker notes
Speaker notes for [slidesMY2.md](slidesMY2.md), the final deck. Total planned time: 4:30.

## Slide 1 — Reimplementing ESC-Net
**Time: 10 seconds**

We reimplemented ESC-Net, based on Effective SAM Combination for Open-Vocabulary Semantic Segmentation. We will explain the model, our seven training runs, and what the results tell us about reproducing the paper.

## Slide 2 — Segmentation from category names
**Time: 25 seconds**

The task is to give the model an image and any list of class names, and it labels every pixel. We train on COCO-Stuff and test zero-shot on five benchmarks. CLIP links words to image features, but its maps are coarse. SAM produces sharp masks from prompts, but cannot name a class. ESC-Net connects them by turning CLIP's image–text correlations into prompts for SAM.

## Slide 3 — The ESC-Net implementation
**Time: 45 seconds**

CLIP first produces image features and text features. Their cosine similarity gives a spatial correlation map for each class. The pseudo prompt generator thresholds and clusters these maps into up to five points and masks per class. SAM's prompt encoder and two-way transformer use these prompts to refine the image features. Vision–language fusion combines the refined features with the correlations and text guidance. Four ESC blocks repeat this process, each updating the correlation, before a decoder with CLIP skip connections predicts the masks. We omit SAM's image encoder.

## Slide 4 — What the paper left for us to decide
**Time: 25 seconds**

The paper leaves many details open, so much of the project was filling the gaps. One important adaptation is class-mean fusion: we average the class-conditioned SAM features, while the paper describes concatenation. Averaging works for any vocabulary size. We initialize the four ESC blocks from SAM's two decoder layers in the order 0, 1, 0, 1, and where the paper points to CAT-Seg, we followed CAT-Seg's code. Our model has 454 million parameters, close to the paper's 451.

## Slide 5 — Seven full training runs
**Time: 40 seconds**

We trained seven full ViT-Large models. Runs one to three explored the prompt softmax and the CLIP resolution, and all landed around 28 on A-150.

Run 4 was the big step, about five points, but it changed four settings at once: dense CLIP features, pre-norm fusion, Q/V-only tuning and a narrower VLF width. Our small ablations suggest dense CLIP features did most of the work.

Run 5 used raw vision features, with no consistent change. Run 6 added learned skip upsampling, and Run 7 added CAT-Seg's training augmentation and per-class SAM features. Interestingly, Run 7's COCO validation score went down while the zero-shot scores went up, which suggests better generalization.

## Slide 6 — Run 7 leads on four of five benchmarks
**Time: 40 seconds**

With sliding-window inference, Run 7 is our best model on four of the five benchmarks, reaching 36.2 on A-150. It beats Run 6 everywhere except PAS-20, where Run 6 stays slightly ahead. We still fall below published ESC-Net, most of all on PC-459. Our re-evaluation of CAT-Seg also comes in below its own published PC-59 number, so we read that remaining gap cautiously.

## Slide 7 — Ablations: what helps, and does SAM?
**Time: 45 seconds**

The smaller-backbone ablations show why one benchmark is not enough. Per-class SAM guidance, raw vision input, and learned skip upsampling all improve A-150, but slightly reduce PC-459. To test whether SAM matters, we bypass it only at evaluation. In the small models, only per-class guidance loses accuracy without SAM. In Run 7, bypassing SAM costs about two points on A-150, so the final model does use SAM.

## Slide 8 — Qualitative results on A-150
**Time: 20 seconds**

Here is a qualitative comparison of Run 7 results. The rows show the input, ground truth, raw CLIP correlation prediction, and final segmentation from the same checkpoint. The final masks are less fragmented and better reflect the large regions in these scenes. The last example still contains spurious regions around the tables and misses small objects. The thin table legs are black in the ground truth, so those pixels are ignored in evaluation. This comparison illustrates the complete refinement pathway: the raw CLIP prediction precedes both the ESC blocks and decoder.

## Slide 9 — Conclusion
**Time: 20 seconds**

We reimplemented ESC-Net's main components and trained seven full configurations. Learned skip upsampling improved all five single-pass scores, and Run 7 gives our best results on four of five benchmarks and relies on SAM. A gap to the published scores remains, largest on PC-459. Thank you.
