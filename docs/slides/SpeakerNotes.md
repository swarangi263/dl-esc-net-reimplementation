# ESC-Net speaker notes
Extracted from [slides.md](slides.md). Total planned time: 5:00.

## Slide 1 — Reimplementing ESC-Net
**Time: 15 seconds**

We reimplemented ESC-Net, based on Effective SAM Combination for Open-Vocabulary Semantic Segmentation. We will explain the model, the choices behind our seven training runs, and what the final benchmark results tell us about reproducing the paper.

## Slide 2 — Segmentation from category names
**Time: about 30 seconds**

The task is to give the model an image and any list of class names, and it labels every pixel. We train on COCO-Stuff, then evaluate on five target benchmarks without additional fine-tuning. CLIP connects language to image features, but its global pretraining does not directly provide detailed segmentation. SAM uses spatial prompts, but does not independently assign arbitrary category names. ESC-Net connects these capabilities by generating prompts automatically from image–text correlations.


## Slide 3 — The ESC-Net implementation
**Time: 50 seconds**

CLIP first produces image features and text features. Their cosine similarity gives a spatial correlation map for each class. The pseudo prompt generator thresholds and clusters these maps into points and masks. SAM’s prompt encoder and two-way transformer use these prompts to refine the image features. Vision–language fusion combines the refined features with the correlations and text guidance. Four ESC blocks repeat this process before a decoder with CLIP skip connections predicts the masks. We omit SAM’s image encoder. 


## Slide 4 — What the paper left for us to decide
**Time: about 30 seconds**

The paper leaves many details open, so much of the project was filling gaps. One important adaptation is class-mean fusion: we average the class-conditioned SAM features before projection, while the paper describes concatenation.
So any vocabulary size works, and we initialized four blocks from SAM's two layers as 0, 1, 0, 1. 

Where the paper points to CAT-Seg, we followed CAT-Seg's code. Our model has 454 million parameters, almost exactly the paper's 451.

## Slide 5 — Seven full training runs
**Time: about 40 seconds**

We trained seven full ViT-Large models.
Runs one to three establish the implementation and native-resolution backbone and all landed around 28 on A-150

Run 4 was the big step of plus 5 points with dense CLIP features, pre-norm fusion, Q/V-only tuning and a narrower fusion width for VLF. 

Run five retains raw vision magnitudes.
Run 6 added learned skip upsampling from our small-scale ablations of plus 0.8. Run 7 added CAT-Seg's training augmentation and per-class SAM features, reaching 36.2 with sliding windows. Interestingly, its COCO validation score went down while the zero-shot scores went up, so augmentation helps generalization.

## Slide 6 — Run 7 leads on four of five benchmarks
<!-- (pending have to align with current pptx) -->
**Time: 50 seconds**

Run 7 completed sliding-window evaluation reaches 36.21 on A-150, 18.10 on PC-459, 61.07 on PC-59, 96.42 on PAS-20, and 79.99 on PAS-20b. These are our strongest recorded scores on four of the five benchmarks. Compared with Run 6’s sliding windows, the gains are 1.17, 0.15, and 1.78 points on the three contextual datasets, and 0.31 on PAS-20b. PAS-20 decreases by 0.25, and Run six’s single-pass score of 97.08 remains our best there. We still fall below published ESC-Net. CAT-Seg re-evaluation reveals a PC-59 discrepancy, so we interpret that remaining gap cautiously.

## Slide 7 — Ablation gains depend on the benchmark
<!-- check and have to align with current pptx -->
**Time: 45 seconds**

The smaller-backbone ablations show why one benchmark is not enough. Per-class SAM guidance, raw vision input, and learned skip upsampling all improve A-150 relative to reference I, but slightly reduce PC-459. Learned skips build on the raw-input configuration, so their direct effect is plus 0.62 on A-150 and minus 0.11 on PC-459. SAM bypass also depends on the connection: per-class guidance drops from 26.49 to 25.16 when SAM is bypassed. These tests remove a pathway only during evaluation. They are not separately trained models without SAM, and individual runs do not establish statistical significance.


## Slide 8 — Qualitative results on A-150

**Time: 40 seconds**

Here is a qualitative comparison of Run7 results. The rows show the input, ground truth, raw CLIP correlation prediction, and final segmentation from the same checkpoint. The final masks are less fragmented and better reflect the large regions in these scenes. The last example still contains spurious regions around the tables and misses small objects. The thin table legs are black in the ground truth, so those pixels are ignored in evaluation. This comparison illustrates the complete refinement pathway: the raw CLIP prediction precedes both the ESC blocks and decoder, so it does not isolate SAM’s contribution.

## Slide 9 - Conclusion

<!-- add conclusion -->