"""
Test the OpenAI CLIP language branch for ESC-Net.

Checks:
    - CUDA availability
    - OpenAI CLIP checkpoint loading
    - 171 COCO-Stuff class prompts
    - text embedding shape
    - L2 normalization
    - finite values
    - attention-layer trainability

This script does NOT test spatial image features yet.
"""

import argparse

import torch

from datasets.coco_stuff_labels import (
    TRAIN_CLASS_NAMES,
    NUM_CLASSES,
)

from models.clip_encoder import (
    ESCNetCLIPEncoder,
)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default="ViT-B/16",
        choices=[
            "ViT-B/16",
            "ViT-L/14",
        ],
    )

    parser.add_argument(
        "--fine-tune-attention",
        action="store_true",
    )

    return parser.parse_args()


def main():

    args = parse_args()

    print("=" * 70)
    print("ESC-Net CLIP Text Encoder Test")
    print("=" * 70)

    print()
    print("PyTorch version:", torch.__version__)
    print("PyTorch CUDA build:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():

        device = "cuda"

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

        print(
            "GPU count:",
            torch.cuda.device_count(),
        )

    else:

        device = "cpu"

        print()
        print(
            "WARNING: CUDA unavailable. "
            "Running CLIP on CPU."
        )

    print()
    print("CLIP model:", args.model)
    print("Device:", device)
    print(
        "Fine-tune attention:",
        args.fine_tune_attention,
    )

    # ---------------------------------------------------------
    # Dataset vocabulary
    # ---------------------------------------------------------

    class_names = TRAIN_CLASS_NAMES

    assert len(class_names) == NUM_CLASSES

    print()
    print("Number of classes:", len(class_names))

    print()
    print("First 10 classes:")

    for index, name in enumerate(
        class_names[:10]
    ):
        print(
            f"  {index:3d}: {name}"
        )

    # ---------------------------------------------------------
    # Load CLIP
    # ---------------------------------------------------------

    print()
    print("Loading OpenAI CLIP...")

    encoder = ESCNetCLIPEncoder(
        model_name=args.model,
        device=device,
        fine_tune_attention=args.fine_tune_attention,
    )

    print("CLIP loaded.")

    # ---------------------------------------------------------
    # Inspect prompts
    # ---------------------------------------------------------

    prompts = encoder.build_prompts(
        class_names[:5]
    )

    print()
    print("Example prompts:")

    for prompt in prompts:
        print(" ", prompt)

    # ---------------------------------------------------------
    # Encode all 171 classes
    # ---------------------------------------------------------

    print()
    print("Encoding text...")

    with torch.no_grad():

        text_features = encoder.encode_text(
            class_names,
            normalize=True,
        )

    print()
    print(
        "Text feature shape:",
        tuple(text_features.shape),
    )

    print(
        "Text feature dtype:",
        text_features.dtype,
    )

    print(
        "Text feature device:",
        text_features.device,
    )

    # ---------------------------------------------------------
    # Sanity checks
    # ---------------------------------------------------------

    finite = torch.isfinite(
        text_features
    ).all()

    print(
        "All values finite:",
        finite.item(),
    )

    norms = text_features.norm(
        dim=-1
    )

    print(
        "Norm min:",
        norms.min().item(),
    )

    print(
        "Norm max:",
        norms.max().item(),
    )

    print(
        "Norm mean:",
        norms.mean().item(),
    )

    assert text_features.ndim == 2

    assert text_features.shape[0] == NUM_CLASSES

    assert torch.isfinite(
        text_features
    ).all()

    assert torch.allclose(
        norms,
        torch.ones_like(norms),
        atol=1e-4,
        rtol=1e-4,
    )

    # ---------------------------------------------------------
    # Parameter information
    # ---------------------------------------------------------

    parameter_counts = (
        encoder.count_parameters()
    )

    print()
    print("Parameters:")
    print(
        "  Total:",
        parameter_counts["total"],
    )

    print(
        "  Trainable:",
        parameter_counts["trainable"],
    )

    trainable_names = (
        encoder.get_trainable_parameter_names()
    )

    print()
    print(
        "Number of trainable parameter tensors:",
        len(trainable_names),
    )

    if args.fine_tune_attention:

        print()
        print(
            "First 20 trainable parameter names:"
        )

        for name in trainable_names[:20]:
            print(
                " ",
                name,
            )

        assert len(trainable_names) > 0

        for name in trainable_names:

            if ".attn." not in name:
                raise AssertionError(
                    "Unexpected trainable parameter: "
                    f"{name}"
                )

    print()
    print("=" * 70)
    print("CLIP TEXT ENCODER TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()