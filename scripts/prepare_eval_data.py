"""
Convert the zero-shot benchmarks' raw annotations into label maps that
datasets/benchmarks.py reads (validation sets only). Follows CAT-Seg's
datasets/prepare_*.py, so the labels match the protocol ESC-Net
reports (paper Sec. 4.1). Class lists are in datasets/meta/.

    a150   ADEChallengeData2016/annotations/validation/*.png
           -> annotations_detectron2/validation/*.png
           label - 1 (0 "other" -> 255 ignore)

    a847   ADE20K_2021_17_01 (index_ade20k.pkl + *_seg.png)
           -> images_detectron2/validation/*.jpg
              annotations_detectron2/validation/*.tif   (uint16)
           shorter side resized to 512 if larger (PIL instead of
           CAT-Seg's cv2, so images differ very slightly), 847
           classes, unlisted objects -> 65535 ignore

    pc     VOCdevkit/VOC2010/trainval/*.mat (459-class LabelMap)
           -> annotations_detectron2/pc459_val/*.tif   (uint16)
              LabelMap - 1 (0 unlabeled -> 65535 ignore)
           -> annotations_detectron2/pc59_val/*.png
              59 classes, everything else -> 255 ignore
           CAT-Seg builds PC-59 from trainval_merged.json, whose link
           is dead; the same 59-class mapping is applied to the .mat
           files here.

    voc    VOCdevkit/VOC2012/SegmentationClass/*.png (val.txt)
           -> annotations_detectron2/val/*.png      PAS-20: background -> 255
           -> annotations_detectron2_bg/val/*.png   PAS-20b: background -> 20
           images whose PAS-20 label is all ignore are skipped (as in
           CAT-Seg), for both.

Usage:
    python scripts/prepare_eval_data.py --data-root data/eval --dataset a150
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


META_DIR = Path(__file__).resolve().parents[1] / "datasets" / "meta"

# PASCAL-Context labels.txt ids (1-based, 0 = background) of the 59
# classes, in pc59.json order (CAT-Seg / mmsegmentation).
PC59_IDS = sorted([
    2, 259, 260, 415, 324, 9, 258, 144, 18, 19, 22, 23, 397, 25, 284,
    158, 159, 416, 33, 162, 420, 454, 295, 296, 427, 44, 45, 46, 308, 59,
    440, 445, 31, 232, 65, 354, 424, 68, 326, 72, 458, 34, 207, 80, 355,
    85, 347, 220, 349, 360, 98, 187, 104, 105, 366, 189, 368, 113, 115,
])


def prepare_a150(root):

    base = root / "ADEChallengeData2016"
    out_dir = base / "annotations_detectron2" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in tqdm(sorted((base / "annotations" / "validation").glob("*.png"))):
        label = np.asarray(Image.open(path))
        # uint8: 0 wraps around to 255.
        Image.fromarray(label - 1).save(out_dir / path.name)


def prepare_a847(root):

    base = root / "ADE20K_2021_17_01"
    if not base.exists():
        print(f"{base} not found, skipped")
        return

    with open(base / "index_ade20k.pkl", "rb") as f:
        index = pickle.load(f)

    with open(META_DIR / "ade847_id_to_train_id.json") as f:
        id_map = {int(k): v for k, v in json.load(f).items()}

    image_out = base / "images_detectron2" / "validation"
    label_out = base / "annotations_detectron2" / "validation"
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    files = [
        (folder, name)
        for folder, name in zip(index["folder"], index["filename"])
        if name.split("_")[1] == "val"
    ]

    for folder, name in tqdm(files):

        # folder is relative to the directory holding ADE20K_2021_17_01.
        image_path = root / folder / name
        image = Image.open(image_path).convert("RGB")

        seg = np.asarray(Image.open(str(image_path).replace(".jpg", "_seg.png")))
        objects = (seg[:, :, 0] // 10).astype(np.int32) * 256 + seg[:, :, 1]

        w, h = image.size
        if min(w, h) > 512:
            scale = 512 / min(w, h)
            size = (round(w * scale), round(h * scale))
            image = image.resize(size, Image.BILINEAR)
            objects = np.asarray(
                Image.fromarray(objects).resize(size, Image.NEAREST)
            )

        label = np.full(objects.shape, 65535, dtype=np.uint16)
        for obj_id in np.unique(objects):
            if obj_id in id_map:
                label[objects == obj_id] = id_map[obj_id]

        image.save(image_out / name)
        Image.fromarray(label).save(label_out / name.replace(".jpg", ".tif"))


def prepare_pc(root):

    import scipy.io

    base = root / "VOCdevkit" / "VOC2010"

    pc459_dir = base / "annotations_detectron2" / "pc459_val"
    pc59_dir = base / "annotations_detectron2" / "pc59_val"
    pc459_dir.mkdir(parents=True, exist_ok=True)
    pc59_dir.mkdir(parents=True, exist_ok=True)

    to_pc59 = np.full(460, 255, dtype=np.uint8)
    to_pc59[PC59_IDS] = np.arange(len(PC59_IDS))

    ids = (META_DIR / "pascal_context_val.txt").read_text().split()
    missing = 0

    for image_id in tqdm(ids):
        path = base / "trainval" / f"{image_id}.mat"
        if not path.exists():
            # Skipped, as in CAT-Seg.
            missing += 1
            continue

        label = scipy.io.loadmat(path)["LabelMap"]
        label = label.astype(np.int64)

        pc459 = np.where(label > 0, label - 1, 65535).astype(np.uint16)
        Image.fromarray(pc459).save(pc459_dir / f"{image_id}.tif")
        Image.fromarray(to_pc59[label]).save(pc59_dir / f"{image_id}.png")

    print(f"{len(ids) - missing} images, {missing} val ids without a .mat file")


def prepare_voc(root):

    base = root / "VOCdevkit" / "VOC2012"

    out_dir = base / "annotations_detectron2" / "val"
    out_dir_bg = base / "annotations_detectron2_bg" / "val"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_bg.mkdir(parents=True, exist_ok=True)

    # 0 background, 1..20 classes, 255 boundary.
    to_pas20 = np.full(256, 255, dtype=np.uint8)
    to_pas20[1:21] = np.arange(20)
    to_pas20b = to_pas20.copy()
    to_pas20b[0] = 20

    ids = (base / "ImageSets" / "Segmentation" / "val.txt").read_text().split()

    for image_id in tqdm(ids):
        # Palette png: the pixel values are the class ids.
        label = np.asarray(Image.open(base / "SegmentationClass" / f"{image_id}.png"))

        pas20 = to_pas20[label]
        if (pas20 == 255).all():
            continue

        Image.fromarray(pas20).save(out_dir / f"{image_id}.png")
        Image.fromarray(to_pas20b[label]).save(out_dir_bg / f"{image_id}.png")


PREPARE = {
    "a150": prepare_a150,
    "a847": prepare_a847,
    "pc": prepare_pc,
    "voc": prepare_voc,
}


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/eval")
    parser.add_argument("--dataset", choices=list(PREPARE) + ["all"], required=True)
    args = parser.parse_args()

    names = list(PREPARE) if args.dataset == "all" else [args.dataset]

    for name in names:
        print(f"Preparing {name} ...", flush=True)
        PREPARE[name](Path(args.data_root))

    print("Done.")


if __name__ == "__main__":
    main()
