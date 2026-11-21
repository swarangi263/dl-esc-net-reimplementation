"""
COCO-Stuff classes. stuffthingmaps use raw IDs 0..181 (255 = void);
11 of the 182 have no annotations, leaving the 171 training classes,
remapped to contiguous IDs 0..170 (255 stays ignore).
"""

import torch

IGNORE_INDEX = 255
NUM_CLASSES = 171


# Index = raw pixel value in stuffthingmaps.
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


# COCO thing classes without annotations in COCO-Stuff.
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


VALID_RAW_IDS = [
    raw_id
    for raw_id in range(len(RAW_CLASS_NAMES))
    if raw_id not in INVALID_RAW_IDS
]


assert len(RAW_CLASS_NAMES) == 182
assert len(INVALID_RAW_IDS) == 11
assert len(VALID_RAW_IDS) == NUM_CLASSES


# Index = training ID.
TRAIN_CLASS_NAMES = [RAW_CLASS_NAMES[raw_id] for raw_id in VALID_RAW_IDS]


assert len(TRAIN_CLASS_NAMES) == NUM_CLASSES


RAW_TO_TRAIN_ID = {
    raw_id: train_id for train_id, raw_id in enumerate(VALID_RAW_IDS)
}


# uint8 raw value -> training ID, IGNORE_INDEX by default.
RAW_TO_TRAIN_LUT = torch.full(
    (256,), fill_value=IGNORE_INDEX, dtype=torch.long
)

for raw_id, train_id in RAW_TO_TRAIN_ID.items():
    RAW_TO_TRAIN_LUT[raw_id] = train_id


def remap_mask(mask: torch.Tensor) -> torch.Tensor:
    """Raw [H, W] mask (0..181, 255) -> long [H, W] (0..170, 255)."""

    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"mask must be torch.Tensor, got {type(mask)}")

    if mask.ndim != 2:
        raise ValueError(f"Expected [H,W] mask, got shape {tuple(mask.shape)}")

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
