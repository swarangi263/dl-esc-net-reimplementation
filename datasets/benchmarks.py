"""
Zero-shot evaluation benchmarks (paper Sec. 4.1, Table 1).

Labels are the files written by scripts/prepare_eval_data.py, which
follows CAT-Seg; class names are CAT-Seg's lists (datasets/meta/).
Images are returned at their original size and labels are never
resized, so mIoU is measured at the original resolution.

    name    classes  labels                   ignore
    a847    847      16-bit tif               65535
    pc459   459      16-bit tif               65535
    a150    150      png                      255
    pc59    59       png                      255
    pas20   20       png (background ignored) 255
    pas20b  20 + bg  png (background = 20)    255

PAS-20b is scored over 21 classes: the model is prompted with the 20
VOC classes plus 39 PASCAL-Context classes (voc20b.json), and every
prediction of one of those 39 counts as background (CAT-Seg's
VOCbEvaluator).

Expected layout under the eval data root (see docs/SETUP.md Section 5):

    ADE20K_2021_17_01/images_detectron2/validation/*.jpg
    ADE20K_2021_17_01/annotations_detectron2/validation/*.tif
    ADEChallengeData2016/images/validation/*.jpg
    ADEChallengeData2016/annotations_detectron2/validation/*.png
    VOCdevkit/VOC2010/JPEGImages/*.jpg
    VOCdevkit/VOC2010/annotations_detectron2/pc459_val/*.tif
    VOCdevkit/VOC2010/annotations_detectron2/pc59_val/*.png
    VOCdevkit/VOC2012/JPEGImages/*.jpg
    VOCdevkit/VOC2012/annotations_detectron2/val/*.png
    VOCdevkit/VOC2012/annotations_detectron2_bg/val/*.png
"""

import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from datasets.build import build_coco_stuff_dataset
from datasets.coco_stuff_labels import IGNORE_INDEX, TRAIN_CLASS_NAMES
from datasets.transforms import build_transform

META_DIR = Path(__file__).resolve().parent / "meta"


# Table 1 order.
BENCHMARKS = {
    "a847": {
        "images": "ADE20K_2021_17_01/images_detectron2/validation",
        "labels": "ADE20K_2021_17_01/annotations_detectron2/validation",
        "label_ext": ".tif",
        "classes": "ade847.json",
        "ignore_index": 65535,
    },
    "pc459": {
        "images": "VOCdevkit/VOC2010/JPEGImages",
        "labels": "VOCdevkit/VOC2010/annotations_detectron2/pc459_val",
        "label_ext": ".tif",
        "classes": "pc459.json",
        "ignore_index": 65535,
    },
    "a150": {
        "images": "ADEChallengeData2016/images/validation",
        "labels": "ADEChallengeData2016/annotations_detectron2/validation",
        "label_ext": ".png",
        "classes": "ade150.json",
        "ignore_index": 255,
    },
    "pc59": {
        "images": "VOCdevkit/VOC2010/JPEGImages",
        "labels": "VOCdevkit/VOC2010/annotations_detectron2/pc59_val",
        "label_ext": ".png",
        "classes": "pc59.json",
        "ignore_index": 255,
    },
    "pas20": {
        "images": "VOCdevkit/VOC2012/JPEGImages",
        "labels": "VOCdevkit/VOC2012/annotations_detectron2/val",
        "label_ext": ".png",
        "classes": "voc20.json",
        "ignore_index": 255,
    },
    "pas20b": {
        "images": "VOCdevkit/VOC2012/JPEGImages",
        "labels": "VOCdevkit/VOC2012/annotations_detectron2_bg/val",
        "label_ext": ".png",
        "classes": "voc20b.json",
        "ignore_index": 255,
        "background_index": 20,
    },
}


class SemSegEvalDataset(Dataset):
    """
    One sample per label file; the image is <image_dir>/<stem>.jpg.
    Image directories may hold more images than are labelled (VOC).
    """

    def __init__(self, image_dir, label_dir, label_ext, transform):
        super().__init__()

        self.transform = transform

        label_dir = Path(label_dir)
        image_dir = Path(image_dir)

        self.samples = [
            (image_dir / f"{path.stem}.jpg", path)
            for path in sorted(label_dir.glob(f"*{label_ext}"))
        ]

        if not self.samples:
            raise RuntimeError(f"No *{label_ext} labels in {label_dir}")

        missing = [
            str(image) for image, _ in self.samples if not image.exists()
        ]
        if missing:
            raise RuntimeError(
                f"{len(missing)} labels without an image, e.g. {missing[0]}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label_path = self.samples[index]

        # 16-bit tifs open as mode "I;16"; values are kept.
        image, mask = self.transform(
            Image.open(image_path).convert("RGB"), Image.open(label_path)
        )

        return {"image": image, "mask": mask, "image_id": image_path.stem}


def load_class_names(filename):

    with open(META_DIR / filename) as f:
        return json.load(f)


def benchmark_available(name, data_root):

    return (
        name == "coco"
        or (Path(data_root) / BENCHMARKS[name]["labels"]).is_dir()
    )


def build_benchmark(name, data_root):
    """
    Parameters
    ----------
    name : "coco" or a key of BENCHMARKS
    data_root : eval data root (COCO-Stuff root for "coco")

    Returns
    -------
    dict
        dataset, class_names, ignore_index, background_index (or None)
    """

    # Full-resolution images and labels (batch size 1).
    if name == "coco":
        return {
            "dataset": build_coco_stuff_dataset(
                image_dir=f"{data_root}/images/val2017",
                mask_dir=f"{data_root}/annotations/val2017",
                image_size=None,
                resize_mask=False,
            ),
            "class_names": TRAIN_CLASS_NAMES,
            "ignore_index": IGNORE_INDEX,
            "background_index": None,
        }

    spec = BENCHMARKS[name]
    root = Path(data_root)

    return {
        "dataset": SemSegEvalDataset(
            root / spec["images"],
            root / spec["labels"],
            spec["label_ext"],
            build_transform(image_size=None, resize_mask=False),
        ),
        "class_names": load_class_names(spec["classes"]),
        "ignore_index": spec["ignore_index"],
        "background_index": spec.get("background_index"),
    }
