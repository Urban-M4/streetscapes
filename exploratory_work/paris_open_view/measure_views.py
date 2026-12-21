"""Measure how much of the view above every 360° photo is sky, and draw contact sheets to check it."""

import argparse
import math
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio.features
from affine import Affine
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from PIL import Image
from rasterio.errors import NotGeoreferencedWarning
from tqdm import tqdm

from streetscapes.utils.db_access import get_image_path, iter_segmentations, open_project

# masks are in pixel coordinates
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

TIMEZONE = "Europe/Paris"
OUTPUT_DIR = Path(__file__).parent / "output"

# grid for a whole photo, of which only the half above the horizon is used
# the model works at 384 x 384, so more detail adds nothing
GRID_HEIGHT, GRID_WIDTH = 256, 512

# what each grid cell can be, with its colour on the contact sheet
# "other" is any other label, and "unlabelled" is where the model found nothing
CLASSES = {
    "unlabelled": "#000000",
    "other": "#8c8c8c",
    "tunnel": "#d1495b",
    "building": "#d9b382",
    "vegetation": "#4f8a4c",
    "sky": "#a9d3ee",
}

FULL_360 = "360°, complete"


# =====================================================
# SECTION: Photos
# =====================================================


def has_mixed_segments(labels, fused: list[str]) -> bool:
    """Tell whether transformers' label fusing may have mixed up the segments.

    Fused labels should appear once per photo, so a repeat means the instances were mixed up.
    """
    labels = list(labels)
    return any(labels.count(label) > 1 for label in fused)


def load_photos(db, run: str, fused: list[str]) -> pd.DataFrame:
    """Load the metadata of the segmented photos, without those with mixed-up segments."""
    segs = db.con.sql(
        "SELECT CAST(image AS VARCHAR) AS image, labels FROM segmentations WHERE run = ?",
        params=[run],
    ).df()
    mixed = segs.labels.map(lambda labels: has_mixed_segments(labels, fused)).astype(bool)
    print(f"leaving out {mixed.sum():,} of {len(segs):,} photos with mixed-up segments")

    meta = db.con.sql(
        """
        SELECT CAST(image AS VARCHAR) AS image, CAST(id AS VARCHAR) AS id, is_pano, captured_at, sequence,
            width / height AS ratio, ST_X(geometry) AS lon, ST_Y(geometry) AS lat
        FROM panoramax
        WHERE image IS NOT NULL
        """
    ).df()
    photos = segs.loc[~mixed, ["image"]].drop_duplicates()
    photos = photos.merge(meta.drop_duplicates("image"), on="image", how="left")
    return photos.sort_values("image", ignore_index=True)


def add_kind(photos: pd.DataFrame, project: str, workers: int) -> pd.DataFrame:
    """Sort the photos into complete 360° photos and other kinds.

    Note, `is_pano` only means the photo wraps sideways, so a 2:1 ratio is also needed for it to cover the full height. A 2:1 photo without `is_pano` is treated as flat.
    """

    def file_ratio(uuid):
        try:
            with Image.open(get_image_path(uuid, project=project, err=FileNotFoundError)) as im:
                return im.width / im.height
        except OSError:
            return np.nan

    # the metadata has no size for some photos, so look at the file instead
    unsized = photos.ratio.isna() & photos.is_pano.eq(True)
    if unsized.any():
        with ThreadPoolExecutor(workers) as pool:
            ratios = list(tqdm(pool.map(file_ratio, photos.image[unsized]), total=unsized.sum(), desc="photo sizes"))
        photos.loc[unsized, "ratio"] = ratios

    two_to_one = (photos.ratio - 2).abs() < 0.02
    marked = photos.is_pano.map({True: "360", False: "flat"}).fillna("unknown")
    photos["kind"] = np.select(
        [
            marked.eq("360") & two_to_one,
            marked.eq("360"),
            marked.eq("flat"),
        ],
        [FULL_360, "360°, cropped or of unknown size", "flat"],
        default="unknown",
    )
    return photos


def summarise_coverage(photos: pd.DataFrame):
    """Print the kinds of photos, and how the complete 360° photos are spread over the year."""
    print(f"\n{len(photos):,} usable photos by kind:")
    print(photos.kind.value_counts().to_string())

    # some turn out to be padded later on, see `has_black_top`
    panos = photos[photos.kind == FULL_360]
    print(f"\n{len(panos):,} complete 360° photos in {panos.sequence.nunique():,} sequences")
    months = pd.to_datetime(panos.captured_at, utc=True).dt.tz_convert(TIMEZONE).dt.month
    print("\n360° photos per month:")
    print(months.value_counts().reindex(range(1, 13), fill_value=0).to_frame().T.to_string(index=False))


# =====================================================
# SECTION: Shares
# =====================================================


def grey_version(im: Image.Image) -> np.ndarray:
    """Return a small greyscale version of a photo."""
    # decode at a lower resolution, which is faster
    im.draft("L", (GRID_WIDTH, GRID_HEIGHT))
    return np.asarray(im.convert("L"))


def has_black_top(grey: np.ndarray) -> bool:
    """Tell whether a cropped photo was padded with black to make it 2:1, which hides what is overhead."""
    # JPEG compression can make black slightly lighter, whilst even a night sky has brighter spots
    return bool(grey[: max(1, len(grey) // 50)].max() < 16)


def outline_mask(outline, photo_width: int, photo_height: int) -> np.ndarray:
    """Rasterise the part of an outline above the horizon.

    Holes are stored as separate polygons, so rasterising the whole outline at once would fill them in. The mask is flipped for each ring instead.
    """
    # outline coordinates count from the centre of the first pixel, not from its corner
    to_photo = Affine.translation(-0.5, -0.5) * Affine.scale(photo_width / GRID_WIDTH, photo_height / GRID_HEIGHT)
    mask = np.zeros((GRID_HEIGHT // 2, GRID_WIDTH), bool)
    for ring in outline.geoms:
        if not ring.is_empty:
            mask ^= rasterio.features.rasterize([ring], out_shape=mask.shape, transform=to_photo, dtype=np.uint8).astype(bool)
    return mask


def class_grid(segmentation, photo_width: int, photo_height: int) -> np.ndarray:
    """Return the class above the horizon of each grid cell, as its position in `CLASSES`."""
    names = list(CLASSES)
    grid = np.zeros((GRID_HEIGHT // 2, GRID_WIDTH), np.uint8)

    # segments only overlap along their edges, where the later class in `CLASSES` wins
    numbered = [(names.index(inst.label if inst.label in names else "other"), inst) for inst in segmentation.instances]
    for number, inst in sorted(numbered, key=lambda pair: pair[0]):
        grid[outline_mask(inst.polygon, photo_width, photo_height)] = number
    return grid


def view_shares(grid: np.ndarray) -> dict[str, float]:
    """Return the share of the view above the horizon that each class takes up.

    A 360° photo stretches the area overhead across its full width, so each row is weighted by the cosine of its angle above the horizon. Every direction then counts equally. N.B. this is not the standard sky view factor, which also weights by the sine and so gives low obstacles less influence.
    """
    n_rows, n_cols = grid.shape
    elevation = np.pi / 2 * (1 - (np.arange(n_rows) + 0.5) / n_rows)
    weights = np.cos(elevation)
    total = weights.sum() * n_cols
    return {name: float(((grid == number).sum(axis=1) * weights).sum() / total) for number, name in enumerate(CLASSES)}


def measure_views(db, run: str, panos: pd.DataFrame, project: str, batch_size: int, workers: int) -> pd.DataFrame:
    """Calculate the shares of all 360° photos, with the metadata of each photo."""

    def process(item):
        uuid, segmentation = item
        try:
            with Image.open(get_image_path(uuid, project=project, err=FileNotFoundError)) as im:
                # `grey_version` changes the size
                width, height = im.size
                grey = grey_version(im)
        except OSError as err:
            # missing or unreadable image file
            print(f"skipping {uuid}: {err}")
            return None
        grid = class_grid(segmentation, width, height)
        return {"image": uuid, "padded": has_black_top(grey), "brightness": float(grey.mean()), **view_shares(grid)}

    rows = []
    batches = iter_segmentations(run, panos.image, batch_size=batch_size, project=project, con=db)
    with ThreadPoolExecutor(workers) as pool:
        for batch in tqdm(batches, total=math.ceil(len(panos) / batch_size), desc="shares"):
            rows += [row for row in pool.map(process, batch.items()) if row is not None]
    if not rows:
        sys.exit("no 360° photos could be measured")
    views = pd.DataFrame(rows)
    print(f"leaving out {views.padded.sum():,} of {len(views):,} photos that were padded with black at the top")
    return views[~views.padded].drop(columns="padded").merge(panos, on="image", how="left")


def summarise_shares(views: pd.DataFrame):
    """Print how the shares are distributed over the photos."""
    print(f"\nshares of the view above the horizon, over {len(views):,} photos:")
    print(views[list(CLASSES)[::-1]].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).drop(["count", "std"]).round(2).to_string())
    print(f"photos with any tunnel above the horizon: {(views.tunnel > 0).sum():,}")


# =====================================================
# SECTION: Contact sheet
# =====================================================


def pick_spread(views: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Pick random photos spread evenly over the range of sky shares, from most enclosed to most open.

    N.B. rare extremes are picked as often as common values, so the sheet does not show what is typical.
    """
    shuffled = views.sample(frac=1, random_state=seed)
    if len(shuffled) > n:
        step = pd.cut(shuffled.sky, n, labels=False)
        # one photo per step first, then a second one and so on, as some steps may be empty
        turn = shuffled.groupby(step).cumcount()
        shuffled = shuffled.loc[turn.sort_values(kind="stable").index].head(n)
    return shuffled.sort_values("sky")


def draw_sheet(db, run: str, views: pd.DataFrame, project: str, n: int, seed: int, out: Path):
    """Draw photos from most enclosed to most open, each above its classes and shares."""
    if views.empty:
        print(f"no photos to draw for {out.name}")
        return
    picked = pick_spread(views, n, seed)

    # the photos are scattered over the table, so larger batches would read many others too
    palette = np.array([to_rgb(colour) for colour in CLASSES.values()])
    panels = {}
    for batch in iter_segmentations(run, picked.image, batch_size=1, project=project, con=db):
        for uuid, segmentation in batch.items():
            with Image.open(get_image_path(uuid, project=project, err=FileNotFoundError)) as im:
                grid = class_grid(segmentation, *im.size)
                photo = np.asarray(im.convert("RGB").resize((2 * GRID_WIDTH, 2 * GRID_HEIGHT))) / 255
            classes = palette[grid].repeat(2, axis=0).repeat(2, axis=1)
            panels[uuid] = np.vstack([photo, classes])

    n_cols = 5
    n_rows = math.ceil(len(picked) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows + 0.6), squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for number, (ax, view) in enumerate(zip(axes.flat, picked.itertuples()), start=1):
        ax.imshow(panels[view.image])
        # assumed horizon, which shows whether the photo is tilted
        ax.axhline(GRID_HEIGHT, color="white", lw=0.6, ls="--")
        rest = view.other + view.tunnel + view.unlabelled
        ax.set_title(
            f"#{number}: sky {view.sky:.0%}, building {view.building:.0%},\nvegetation {view.vegetation:.0%}, rest {rest:.0%}",
            y=-0.06,
            va="top",
            fontsize=9,
        )

    fig.legend(handles=[Patch(color=colour, label=name) for name, colour in CLASSES.items()], loc="outside upper center", ncols=len(CLASSES))
    fig.savefig(out, dpi=130)
    plt.close(fig)

    # to look up a photo by its number
    listing = picked.assign(number=range(1, len(picked) + 1))[["number", "image", "lat", "lon", "captured_at", *CLASSES]]
    listing.to_csv(out.with_suffix(".csv"), index=False)
    print(f"{len(picked)} photos written to {out}")


def main():
    """Measure the views and draw the contact sheets."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default="paris-colours")
    parser.add_argument("--run", default="maskformer-2026-12-11T10:50:30.276", help="segmentation run ID")
    parser.add_argument("--fused-labels", default="building,vegetation", help="labels passed to `--fuse-labels` in the segmentation run")
    parser.add_argument("--n", type=int, default=40, help="photos on the contact sheet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="only measure this many photos (for testing), written to output/test")
    parser.add_argument("--reuse", action="store_true", help="read the shares of an earlier run, e.g. to draw a sheet with another --seed")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    # keep test runs apart, so that they don't overwrite the full one
    out_dir = OUTPUT_DIR if args.limit is None else OUTPUT_DIR / "test"
    out_dir.mkdir(parents=True, exist_ok=True)

    db = open_project(args.project, read_only=True)
    # the polygons column takes a lot of memory otherwise
    db.raw_sql("SET memory_limit = '4GB'")

    if args.reuse:
        views = pd.read_parquet(out_dir / "views.parquet")
    else:
        photos = add_kind(load_photos(db, args.run, args.fused_labels.split(",")), args.project, args.workers)
        summarise_coverage(photos)

        panos = photos[photos.kind == FULL_360]
        if args.limit is not None:
            panos = panos.sample(min(args.limit, len(panos)), random_state=args.seed)
        views = measure_views(db, args.run, panos, args.project, args.batch_size, args.workers)
        views.to_parquet(out_dir / "views.parquet", index=False)
    summarise_shares(views)

    print()
    draw_sheet(db, args.run, views, args.project, args.n, args.seed, out_dir / "contact_sheet.png")
    # night photos and failed exposures
    draw_sheet(db, args.run, views.nsmallest(20, "brightness"), args.project, 20, args.seed, out_dir / "contact_sheet_dark.png")
    draw_sheet(db, args.run, views.nlargest(10, "brightness"), args.project, 10, args.seed, out_dir / "contact_sheet_bright.png")


if __name__ == "__main__":
    main()
