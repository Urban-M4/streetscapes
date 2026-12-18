"""Extract the colour palette of the buildings and vegetation in every image."""

import argparse
import math
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio.features
from rasterio.errors import NotGeoreferencedWarning
from PIL import Image
from tqdm import tqdm

from palette import keep_pixels, srgb_to_lab, weighted_kmeans
from streetscapes.utils.db_access import get_image_path, iter_segmentations, open_project

# masks are in pixel coordinates
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


def has_mixed_segments(labels, fused: list[str]) -> bool:
    """Tell whether transformers' label fusing bug may have mixed up the segments (see README)."""
    labels = list(labels)
    return any(labels.count(label) > 1 for label in fused)


def layer_mask(segmentation, layer: str, shape: tuple[int, int]) -> np.ndarray:
    """Rasterise the instances of a layer, minus any sky that overlaps them."""

    def rasterise(label):
        polygons = [inst.polygon for inst in segmentation.instances if inst.label == label]
        if not polygons:
            return np.zeros(shape, dtype=bool)
        return rasterio.features.rasterize(polygons, out_shape=shape, dtype=np.uint8) > 0

    return rasterise(layer) & ~rasterise("sky")


def layer_palettes(
    uuid: str,
    segmentation,
    project: str,
    layers: list[str],
    k: int,
    max_pixels: int,
    min_fraction: float,
) -> list[dict]:
    """Compute the palette of each layer of one image, as output rows."""
    with Image.open(get_image_path(uuid, project=project, err=FileNotFoundError)) as im:
        rgb = np.asarray(im.convert("RGB"))
    shape = rgb.shape[:2]

    # seed per image, so that reruns are reproducible
    rng = np.random.default_rng(int(uuid.replace("-", "")[:8], 16))

    rows = []
    for layer in layers:
        mask = layer_mask(segmentation, layer, shape)
        n_pixels = int(mask.sum())
        fraction = n_pixels / mask.size
        base = {"image": uuid, "layer": layer, "fraction": fraction, "n_pixels": n_pixels}

        if fraction < min_fraction:
            rows.append({**base, "rank": -1, "L": np.nan, "a": np.nan, "b": np.nan, "weight": np.nan})
            continue

        # sample more pixels than needed, as the filter drops some
        pixels = rgb[mask]
        if len(pixels) > 4 * max_pixels:
            pixels = pixels[rng.choice(len(pixels), 4 * max_pixels, replace=False)]
        lab = srgb_to_lab(pixels)

        keep = keep_pixels(lab, layer)
        base["kept"] = float(keep.mean())
        lab = lab[keep][:max_pixels]
        if len(lab) < k:
            rows.append({**base, "rank": -1, "L": np.nan, "a": np.nan, "b": np.nan, "weight": np.nan})
            continue
        centres, shares = weighted_kmeans(lab, k=k, rng=rng)

        for rank, ((L, a, b), share) in enumerate(zip(centres, shares)):
            rows.append({**base, "rank": rank, "L": L, "a": a, "b": b, "weight": share})
    return rows


def done_images(out_dir: Path) -> set[str]:
    """Return the images already processed in an earlier run."""
    parts = sorted(out_dir.glob("part-*.parquet"))
    if not parts:
        return set()
    return set(pd.concat(pd.read_parquet(p, columns=["image"]) for p in parts).image)


def main():
    """Extract the palettes of all segmented images of a run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default="paris-colours")
    parser.add_argument("--run", required=True, help="segmentation run ID")
    parser.add_argument("--layers", default="building,vegetation")
    parser.add_argument("--fused-labels", default="", help="labels passed to `--fuse-labels` in the segmentation run, if any")
    parser.add_argument("--k", type=int, default=5, help="colours per image palette")
    parser.add_argument("--max-pixels", type=int, default=4000, help="pixels sampled per layer")
    parser.add_argument("--min-fraction", type=float, default=0.02, help="minimum share of the image a layer must cover")
    parser.add_argument("--limit", type=int, default=None, help="only process this many images (for testing)")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "output" / "image_palettes")
    args = parser.parse_args()
    layers = args.layers.split(",")
    fused = args.fused_labels.split(",")
    args.out.mkdir(parents=True, exist_ok=True)

    db = open_project(args.project, read_only=True)
    # the polygons column takes a lot of memory otherwise
    db.raw_sql("SET memory_limit = '4GB'")
    segs = db.con.sql(
        "SELECT CAST(image AS VARCHAR) AS image, labels FROM segmentations WHERE run = ?",
        params=[args.run],
    ).df()
    mixed = segs.labels.map(lambda labels: has_mixed_segments(labels, fused)).astype(bool)
    print(f"leaving out {mixed.sum():,} of {len(segs):,} images with mixed-up segments")
    segs = segs[~mixed]
    done = done_images(args.out)
    todo = sorted(set(segs.image) - done)
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(segs):,} usable images, {len(done):,} done before, {len(todo):,} to do")
    if not todo:
        return

    # write out every batch, so that a crash loses little
    first_part = len(list(args.out.glob("part-*.parquet")))
    batches = iter_segmentations(args.run, todo, batch_size=args.batch_size, project=args.project, con=db)

    def process(item):
        uuid, segmentation = item
        try:
            return layer_palettes(uuid, segmentation, args.project, layers, args.k, args.max_pixels, args.min_fraction)
        except OSError as err:
            # missing or unreadable image file
            print(f"skipping {uuid}: {err}")
            return []

    with ThreadPoolExecutor(args.workers) as pool:
        for i, batch in enumerate(tqdm(batches, total=math.ceil(len(todo) / args.batch_size))):
            rows = [row for rows in pool.map(process, batch.items()) for row in rows]
            if rows:
                pd.DataFrame(rows).to_parquet(args.out / f"part-{first_part + i:05d}.parquet", index=False)


if __name__ == "__main__":
    main()
