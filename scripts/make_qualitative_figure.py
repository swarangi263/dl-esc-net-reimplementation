"""
Qualitative figure from scripts/predict_masks.py output, AAAI style.

Rows: input image, ground truth, CLIP correlation (argmax of C_v&l),
ESC-Net (ours). Columns: one image each. Full text width (7.0 in),
Times, vector PDF with embedded TrueType fonts (masks are embedded
images), plus a 300 dpi PNG. The largest segments of each mask are
labelled with their class names.

    # contact sheet of all saved images with ids and scores, to choose
    /usr/local/bin/python3 scripts/make_qualitative_figure.py \
        --pred-dir qualitative/a150 --contact

    # figure: automatic pick, or the given ids
    /usr/local/bin/python3 scripts/make_qualitative_figure.py \
        --pred-dir qualitative/a150 [--ids ID1 ID2 ...] [--num 5]
"""

import argparse
import colorsys
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ROWS = [("image", "Image"), ("gt", "Ground truth"),
        ("corr", "CLIP correlation"), ("pred", "ESC-Net (ours)")]
ASPECT = 3 / 4          # cell height / width
FS = 8
FS_LABEL = 7


def palette(num_classes):
    """Distinct, fixed colour per class id; index -1 (ignore) is black."""
    colors = []
    for i in range(num_classes):
        h = (i * 0.61803398875) % 1.0
        s = 0.45 + 0.35 * ((i * 7) % 3) / 2
        v = 0.70 + 0.25 * ((i * 5) % 2)
        colors.append(colorsys.hsv_to_rgb(h, s, v))
    return np.array(colors + [(0.0, 0.0, 0.0)])


def crop(x, aspect=ASPECT):
    """Centre crop to the cell aspect ratio (same crop for every panel)."""
    h, w = x.shape[:2]
    if h / w > aspect:
        new_h = round(w * aspect)
        top = (h - new_h) // 2
        return x[top:top + new_h]
    new_w = round(h / aspect)
    left = (w - new_w) // 2
    return x[:, left:left + new_w]


def colorize(labels, colors):
    return colors[np.where(labels < 0, len(colors) - 1, labels)]


def label_segments(ax, labels, class_names, top=3, min_share=0.04):
    """Class names on the largest segments, at a pixel inside each."""
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = np.argsort(-counts)
    total = labels.size
    for k in order[:top]:
        if counts[k] / total < min_share:
            break
        ys, xs = np.nonzero(labels == ids[k])
        my, mx = np.median(ys), np.median(xs)
        j = np.argmin((ys - my) ** 2 + (xs - mx) ** 2)
        ax.text(xs[j], ys[j], class_names[ids[k]].split(",")[0],
                ha="center", va="center", fontsize=FS_LABEL,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75,
                          pad=0.4))


def load(pred_dir, image_id):
    data = np.load(Path(pred_dir) / f"{image_id}.npz")
    return {key: crop(data[key]) for key in ("image", "gt", "corr", "pred")}


def pick(images, num, min_classes=3):
    """
    Images where ESC-Net clearly improves on the correlation and is good
    itself; ties broken by ESC-Net mIoU.
    """
    candidates = [e for e in images
                  if e["num_classes"] >= min_classes
                  and not np.isnan(e["miou_pred"])]
    candidates.sort(key=lambda e: (e["miou_pred"] - e["miou_corr"])
                    + 0.5 * e["miou_pred"], reverse=True)
    return [e["id"] for e in candidates[:num]]


def figure(pred_dir, ids, class_names, out, width=7.0, labels=True):
    colors = palette(len(class_names))
    n = len(ids)
    left, gap = 0.17, 0.03
    cell_w = (width - left - gap * (n - 1)) / n
    cell_h = cell_w * ASPECT
    height = len(ROWS) * cell_h + (len(ROWS) - 1) * gap

    fig = plt.figure(figsize=(width, height))

    for c, image_id in enumerate(ids):
        panels = load(pred_dir, image_id)
        for r, (key, title) in enumerate(ROWS):
            x0 = (left + c * (cell_w + gap)) / width
            y0 = (height - (r + 1) * cell_h - r * gap) / height
            ax = fig.add_axes([x0, y0, cell_w / width, cell_h / height])
            if key == "image":
                ax.imshow(panels[key], interpolation="bilinear")
            else:
                ax.imshow(colorize(panels[key], colors),
                          interpolation="nearest")
                if labels:
                    label_segments(ax, panels[key], class_names)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
            if c == 0:
                fig.text(0.5 * left / width,
                         (y0 * height + cell_h / 2) / height, title,
                         rotation=90, ha="center", va="center", fontsize=FS)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", dpi=300)
    fig.savefig(out.with_suffix(".png"), facecolor="white", dpi=300)
    print(f"wrote {out.with_suffix('.pdf')} / .png")


def contact_sheet(pred_dir, images, class_names, out, per_row=10):
    """Image / GT / ours for every saved image, with id and scores."""
    colors = palette(len(class_names))
    rows = int(np.ceil(len(images) / per_row))
    fig, axes = plt.subplots(rows * 3, per_row,
                             figsize=(per_row * 1.2, rows * 3 * 0.95))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")
    for i, entry in enumerate(images):
        r, c = divmod(i, per_row)
        panels = load(pred_dir, entry["id"])
        axes[3 * r, c].imshow(panels["image"])
        axes[3 * r, c].set_title(
            f"{entry['id']}\nours {100 * entry['miou_pred']:.0f} / "
            f"corr {100 * entry['miou_corr']:.0f}", fontsize=6)
        axes[3 * r + 1, c].imshow(colorize(panels["gt"], colors))
        axes[3 * r + 2, c].imshow(colorize(panels["pred"], colors))
    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=str, required=True)
    parser.add_argument("--ids", nargs="+", default=None)
    parser.add_argument("--num", type=int, default=5)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--no-labels", action="store_true")
    parser.add_argument("--contact", action="store_true")
    args = parser.parse_args()

    with open(Path(args.pred_dir) / "scores.json") as f:
        meta = json.load(f)
    class_names = meta["class_names"]
    benchmark = meta["benchmark"]

    repo = Path(__file__).resolve().parents[1]

    if args.contact:
        out = Path(args.out) if args.out else (
            Path(args.pred_dir) / f"contact_{benchmark}.png")
        contact_sheet(args.pred_dir, meta["images"], class_names, out)
        return

    ids = args.ids or pick(meta["images"], args.num)
    print("images:", " ".join(ids))
    out = Path(args.out) if args.out else (
        repo / "docs" / "figures" / f"qualitative_{benchmark}")
    figure(args.pred_dir, ids, class_names, out,
           labels=not args.no_labels)


if __name__ == "__main__":
    main()
