"""
Scale check of the SAM pathway: does the SAM block see the image, or
only the prompts?

F_v is L2-normalised before the SAM blocks (ESCNet.encode), so its
channels are ~1/sqrt(C). SAM's dense prompt (mask embedding or
no_mask_embed) is calibrated to be ADDED to SAM's own image
embedding (a LayerNorm output, ~1 per channel). If proj_in(F_v) is
much smaller than the dense prompt, the SAM input is almost all
prompt.

Per ESC block, averaged over the images:

    F_v rms              vision input to the block (normalised F_v in
                         block 1, F'_v of the previous block after)
    raw F_v rms          block 1 only: F_v without L2 normalisation
    proj_in(F_v) rms     image part of the SAM input
    dense rms            dense prompt, prompted / unprompted classes
    sparse rms           sparse prompt tokens
    image share          rms(proj_in(F_v)) / rms(proj_in(F_v) + dense)
    prompted classes     fraction of classes with >= 1 PPG point
    SAM out change:      relative change of the SAM output
      no image             proj_in(F_v) replaced by zeros
      no prompts           sparse and dense prompts replaced by zeros
    F'_v rms, spatial    F'_v magnitude; spatial = share of F'_v that
                         varies over pixels (0 = same at every pixel)
    VLF input: corr / vision
                         rms of the corr-embedding and vision parts of
                         the VLF input projection, i.e. how much each
                         contributes to the first VLF layer

Reading it: "no image" change << "no prompts" change, or image share
near 0, means SAM ignores the image. A small vision part in the VLF
input means the VLF mostly ignores F'_v.

The SAM-change and VLF numbers use up to 16 classes per image,
prompted classes first.

Usage:
    python scripts/check_sam_scale.py --checkpoint runs/<name>/best.pth \
        --benchmark a150 --data-root data/eval --num-images 20
"""

import argparse
from collections import defaultdict

import torch
import torch.nn.functional as F

from datasets.benchmarks import BENCHMARKS, build_benchmark
from evaluate import build_loader
from models import ESCNet


MAX_CLASSES = 16


def rms(x):
    return x.float().pow(2).mean().sqrt().item()


def relative_change(reference, other):
    return (
        (reference - other).float().norm()
        / reference.float().norm().clamp(min=1e-12)
    ).item()


def spatial_share(x):
    """
    Share of x [B, C, H, W] that varies over pixels: rms of x minus its
    per-channel spatial mean, divided by rms of x.
    """
    return rms(x - x.mean(dim=(2, 3), keepdim=True)) / max(rms(x), 1e-12)


def pick_classes(has_prompt):
    """
    Up to MAX_CLASSES class indices, prompted classes first.
    """
    order = torch.cat([
        torch.nonzero(has_prompt).flatten(),
        torch.nonzero(~has_prompt).flatten(),
    ])
    return order[:MAX_CLASSES]


@torch.no_grad()
def check_image(model, image, class_names, stats):

    encoded = model.encode(image, class_names)

    F_v = encoded["vision_features"]
    F_l = encoded["text_features"]
    C_vl = encoded["correlation"]

    raw_F_v, _ = model.clip_encoder.encode_image_multilevel(
        image, intermediate_layers=(), normalize=False,
    )
    stats[0]["raw F_v rms"].append(rms(raw_F_v))

    for index in range(model.num_blocks):

        s = stats[index]
        sam = model.sam_blocks[index]
        vlf = model.vlf_blocks[index]

        ppg_out = model.ppg(C_vl)
        prompts = model.prompt_encoder(
            ppg_out["points"], ppg_out["point_labels"], ppg_out["masks"],
        )

        sparse = prompts["sparse"]
        dense = prompts["dense"]
        dense_pe = prompts["dense_pe"]
        has_prompt = prompts["has_prompt"][0]

        projected = sam.proj_in(F_v)

        s["F_v rms"].append(rms(F_v))
        s["F_v spatial"].append(spatial_share(F_v))
        s["proj_in(F_v) rms"].append(rms(projected))
        s["sparse rms"].append(rms(sparse))
        s["prompted classes"].append(has_prompt.float().mean().item())

        if has_prompt.any():
            s["dense rms (prompted)"].append(rms(dense[:, has_prompt]))
        if (~has_prompt).any():
            s["dense rms (unprompted)"].append(rms(dense[:, ~has_prompt]))

        s["image share"].append(
            rms(projected) / max(rms(projected.unsqueeze(1) + dense), 1e-12)
        )

        # SAM output with the image or the prompts removed
        classes = pick_classes(has_prompt)
        chunk = (sparse[:, classes], dense[:, classes])

        out = sam._refine_chunk(projected, *chunk, dense_pe)
        no_image = sam._refine_chunk(
            torch.zeros_like(projected), *chunk, dense_pe,
        )
        no_prompts = sam._refine_chunk(
            projected,
            torch.zeros_like(chunk[0]),
            torch.zeros_like(chunk[1]),
            dense_pe,
        )

        s["SAM out change: no image"].append(relative_change(out, no_image))
        s["SAM out change: no prompts"].append(relative_change(out, no_prompts))

        # Full ESC block, as in ESCNet.forward
        block = model.esc_block(index, F_v, C_vl, F_l)
        refined = block["vision_features"]

        s["F'_v rms"].append(rms(refined))
        s["F'_v spatial"].append(spatial_share(refined))

        # Contributions to the first VLF layer (input_proj on the
        # concatenation [corr embedding, vision]).
        height, width = C_vl.shape[-2:]

        embedded = vlf.corr_embed(
            C_vl[:, classes].reshape(-1, 1, height, width)
        )

        vision = refined
        if getattr(vlf, "vision_guidance", None) is not None:
            vision = vlf.vision_guidance(vision)

        weight = vlf.vision_block.input_proj.weight
        corr_weight, vision_weight = weight[:, :vlf.dim], weight[:, vlf.dim:]

        corr_part = embedded.permute(0, 2, 3, 1) @ corr_weight.T
        vision_part = vision.permute(0, 2, 3, 1) @ vision_weight.T

        s["VLF input: corr part rms"].append(rms(corr_part))
        s["VLF input: vision part rms"].append(rms(vision_part))
        s["VLF input: vision part spatial"].append(
            spatial_share(vision_part.permute(0, 3, 1, 2))
        )

        F_v = refined
        if block["next_correlation"] is not None:
            C_vl = block["next_correlation"]


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--benchmark", type=str, default="a150",
                        choices=["coco", *BENCHMARKS])
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--num-images", type=int, default=20)
    parser.add_argument("--init", action="store_true",
                        help="Report a freshly initialised model (pretrained "
                             "CLIP + SAM, no training) built from the "
                             "checkpoint's config instead of its weights.")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]

    if args.init:
        model = ESCNet.from_config(config, device="cuda")
        print(f"Weights: fresh init (config of {args.checkpoint})")
    else:
        model = ESCNet.from_config(config, device="cuda", sam_pretrained=False)
        model.load_state_dict(checkpoint["model"])
        print(f"Weights: {args.checkpoint} (iteration {checkpoint['iteration']})")

    model.eval()

    benchmark = build_benchmark(args.benchmark, args.data_root)
    loader = build_loader(benchmark["dataset"], max_images=args.num_images)
    class_names = benchmark["class_names"]
    size = (model.image_size, model.image_size)

    print(f"Benchmark: {args.benchmark}, {len(loader.dataset)} images, "
          f"{len(class_names)} classes, fp32")

    stats = defaultdict(lambda: defaultdict(list))

    for batch in loader:
        image = F.interpolate(
            batch["image"].cuda(), size=size, mode="bicubic",
            align_corners=False, antialias=True,
        )
        check_image(model, image, class_names, stats)

    for index in range(model.num_blocks):
        print(f"\nESC block {index + 1}")
        for name, values in stats[index].items():
            print(f"  {name:32s} {sum(values) / len(values):10.4f}")


if __name__ == "__main__":
    main()
