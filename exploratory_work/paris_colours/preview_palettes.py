"""Draw a contact sheet of images, their layer masks and their palettes."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from extract_colours import layer_mask
from palette import keep_pixels, lab_to_hex, srgb_to_lab
from streetscapes.utils.db_access import get_image_path, get_segmentations

OUTPUT_DIR = Path(__file__).parent / "output"
LAYER_TINTS = {"building": (1.0, 0.2, 0.6), "vegetation": (0.1, 0.9, 0.2)}
DROPPED_TINT = (1.0, 0.85, 0.0)


def draw_palette(ax, rows: pd.DataFrame, title: str):
    """Draw a palette as a horizontal bar, each colour as wide as its share."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    rows = rows[rows["rank"] >= 0].sort_values("rank")
    if rows.empty:
        ax.set_title(f"{title}: too little", fontsize=8)
        return
    left = 0.0
    for colour, weight in zip(lab_to_hex(rows[["L", "a", "b"]].to_numpy()), rows.weight):
        ax.add_patch(plt.Rectangle((left, 0), weight, 1, color=colour))
        left += weight
    ax.set_title(f"{title} ({rows.fraction.iloc[0]:.0%} of image)", fontsize=8)


def main():
    """Draw the contact sheet for a random sample of processed images."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default="paris-colours")
    parser.add_argument("--run", required=True, help="segmentation run ID")
    parser.add_argument("--palettes", type=Path, default=OUTPUT_DIR / "image_palettes")
    parser.add_argument("--n", type=int, default=8, help="number of images")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # pick images with a palette
    palettes = pd.read_parquet(args.palettes)
    with_colour = palettes[palettes["rank"] >= 0].image.unique()
    rng = np.random.default_rng(args.seed)
    images = rng.choice(with_colour, min(args.n, len(with_colour)), replace=False)

    fig, axes = plt.subplots(
        len(images), 3, figsize=(16, 2.6 * len(images)), width_ratios=[4, 4, 2], squeeze=False
    )
    for uuid, (ax_img, ax_mask, ax_pal) in zip(images, axes):
        with Image.open(get_image_path(uuid, project=args.project)) as im:
            rgb = np.asarray(im.convert("RGB"))
        ax_img.imshow(rgb)
        ax_img.set_title(uuid, fontsize=7)
        ax_img.axis("off")

        # dimmed image with tinted masks
        seg = next(s for s in get_segmentations(uuid, project=args.project) if s.id == args.run)
        overlay = rgb / 255.0 * 0.35
        for layer, tint in LAYER_TINTS.items():
            mask = layer_mask(seg, layer, rgb.shape[:2])
            if mask.any():
                overlay[mask] = 0.5 * overlay[mask] / 0.35 + 0.5 * np.array(tint)

                dropped = mask.copy()
                dropped[mask] = ~keep_pixels(srgb_to_lab(rgb[mask]), layer)
                overlay[dropped] = DROPPED_TINT
        ax_mask.imshow(np.clip(overlay, 0, 1))
        ax_mask.set_title("building (pink), vegetation (green), left out (yellow)", fontsize=7)
        ax_mask.axis("off")

        # palettes
        ax_pal.axis("off")
        rows = palettes[palettes.image == uuid]
        for i, layer in enumerate(LAYER_TINTS):
            draw_palette(ax_pal.inset_axes([0, 0.55 - 0.5 * i, 1, 0.3]), rows[rows.layer == layer], layer)

    fig.tight_layout()
    out = OUTPUT_DIR / "preview_palettes.png"
    fig.savefig(out, dpi=110)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
