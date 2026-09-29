"""
COCO-Stuff label definitions and remapping for ESC-Net.

Official COCO-Stuff stuffthingmaps:
    raw pixel values: 0 ... 181
    void/unlabeled:   255

There are 182 possible raw IDs, but 11 COCO thing classes have
no segmentation annotations. Therefore:

    182 - 11 = 171 valid semantic classes

ESC-Net is trained using these 171 semantic categories.

We remap:

    raw COCO-Stuff ID
            ↓
    contiguous ESC-Net training ID
            ↓
           0...170

Void/unlabeled pixels remain 255.
"""

import torch


IGNORE_INDEX = 255
NUM_CLASSES = 171


# ---------------------------------------------------------------------
# Raw class names
#
# Index in this list == raw pixel value in stuffthingmaps.
#
# Example:
#   RAW_CLASS_NAMES[0]   -> person
#   RAW_CLASS_NAMES[1]   -> bicycle
#   ...
#   RAW_CLASS_NAMES[181] -> wood
# ---------------------------------------------------------------------

RAW_CLASS_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "street sign",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "hat",
    "backpack",
    "umbrella",
    "shoe",
    "eye glasses",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "plate",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "mirror",
    "dining table",
    "window",
    "desk",
    "toilet",
    "door",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "blender",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
    "hair brush",
    "banner",
    "blanket",
    "branch",
    "bridge",
    "building-other",
    "bush",
    "cabinet",
    "cage",
    "cardboard",
    "carpet",
    "ceiling-other",
    "ceiling-tile",
    "cloth",
    "clothes",
    "clouds",
    "counter",
    "cupboard",
    "curtain",
    "desk-stuff",
    "dirt",
    "door-stuff",
    "fence",
    "floor-marble",
    "floor-other",
    "floor-stone",
    "floor-tile",
    "floor-wood",
    "flower",
    "fog",
    "food-other",
    "fruit",
    "furniture-other",
    "grass",
    "gravel",
    "ground-other",
    "hill",
    "house",
    "leaves",
    "light",
    "mat",
    "metal",
    "mirror-stuff",
    "moss",
    "mountain",
    "mud",
    "napkin",
    "net",
    "paper",
    "pavement",
    "pillow",
    "plant-other",
    "plastic",
    "platform",
    "playingfield",
    "railing",
    "railroad",
    "river",
    "road",
    "rock",
    "roof",
    "rug",
    "salad",
    "sand",
    "sea",
    "shelf",
    "sky-other",
    "skyscraper",
    "snow",
    "solid-other",
    "stairs",
    "stone",
    "straw",
    "structural-other",
    "table",
    "tent",
    "textile-other",
    "towel",
    "tree",
    "vegetable",
    "wall-brick",
    "wall-concrete",
    "wall-other",
    "wall-panel",
    "wall-stone",
    "wall-tile",
    "wall-wood",
    "water-other",
    "waterdrops",
    "window-blind",
    "window-other",
    "wood",
]


# ---------------------------------------------------------------------
# Raw IDs corresponding to COCO thing categories that have no
# segmentation annotations in COCO-Stuff.
#
# These values therefore need to be excluded from the 171-class set.
# ---------------------------------------------------------------------

INVALID_RAW_IDS = {
    11,  # street sign
    25,  # hat
    28,  # shoe
    29,  # eye glasses
    44,  # plate
    65,  # mirror
    67,  # window
    68,  # desk
    70,  # door
    82,  # blender
    90,  # hair brush
}


# ---------------------------------------------------------------------
# Build list of valid raw IDs.
# ---------------------------------------------------------------------

VALID_RAW_IDS = [
    raw_id
    for raw_id in range(len(RAW_CLASS_NAMES))
    if raw_id not in INVALID_RAW_IDS
]


assert len(RAW_CLASS_NAMES) == 182
assert len(INVALID_RAW_IDS) == 11
assert len(VALID_RAW_IDS) == NUM_CLASSES


# ---------------------------------------------------------------------
# Training class names.
#
# Their index corresponds exactly to the contiguous ESC-Net training ID.
#
# Example:
#
#   TRAIN_CLASS_NAMES[0] -> "person"
#   TRAIN_CLASS_NAMES[1] -> "bicycle"
#   ...
#   len(TRAIN_CLASS_NAMES) == 171
# ---------------------------------------------------------------------

TRAIN_CLASS_NAMES = [
    RAW_CLASS_NAMES[raw_id]
    for raw_id in VALID_RAW_IDS
]


assert len(TRAIN_CLASS_NAMES) == NUM_CLASSES


# ---------------------------------------------------------------------
# raw ID -> training ID dictionaries
# ---------------------------------------------------------------------

RAW_TO_TRAIN_ID = {
    raw_id: train_id
    for train_id, raw_id in enumerate(VALID_RAW_IDS)
}


TRAIN_TO_RAW_ID = {
    train_id: raw_id
    for raw_id, train_id in RAW_TO_TRAIN_ID.items()
}


# ---------------------------------------------------------------------
# Fast lookup table.
#
# LUT contains 256 positions because masks are uint8.
#
# Default everything to IGNORE_INDEX.
# Valid raw labels are overwritten with contiguous IDs.
# ---------------------------------------------------------------------

RAW_TO_TRAIN_LUT = torch.full(
    (256,),
    fill_value=IGNORE_INDEX,
    dtype=torch.long,
)

for raw_id, train_id in RAW_TO_TRAIN_ID.items():
    RAW_TO_TRAIN_LUT[raw_id] = train_id


def remap_mask(
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Convert a raw COCO-Stuff mask into contiguous ESC-Net IDs.

    Parameters
    ----------
    mask : torch.Tensor
        Raw mask with shape [H, W].

        Expected values:
            valid raw IDs: 0...181
            void:          255

    Returns
    -------
    torch.LongTensor
        Shape [H, W].

        Values:
            semantic classes: 0...170
            ignored pixels:   255
    """

    if not isinstance(mask, torch.Tensor):
        raise TypeError(
            f"mask must be torch.Tensor, got {type(mask)}"
        )

    if mask.ndim != 2:
        raise ValueError(
            f"Expected [H,W] mask, got shape {tuple(mask.shape)}"
        )

    mask = mask.long()

    if mask.min() < 0 or mask.max() > 255:
        raise ValueError(
            "COCO-Stuff mask contains values outside [0,255]. "
            f"Observed range: "
            f"{mask.min().item()} to {mask.max().item()}"
        )

    lut = RAW_TO_TRAIN_LUT.to(mask.device)

    remapped = lut[mask]

    return remapped


def get_class_names():
    """
    Return the 171 ESC-Net / COCO-Stuff training class names.
    """

    return list(TRAIN_CLASS_NAMES)


def get_num_classes():
    return NUM_CLASSES