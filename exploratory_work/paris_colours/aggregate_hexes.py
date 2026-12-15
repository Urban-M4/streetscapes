"""Merge the image palettes into a palette per H3 hexagon, layer and month."""

import argparse
import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from palette import lab_to_hex, weighted_kmeans
from streetscapes.utils.db_access import open_project

TIMEZONE = "Europe/Paris"
OUTPUT_DIR = Path(__file__).parent / "output"


def load_image_info(project: str) -> pd.DataFrame:
    """Load the location, local month and sequence of each downloaded image."""
    db = open_project(project, read_only=True)
    df = db.con.sql(
        """
        SELECT CAST(image AS VARCHAR) AS image, captured_at, sequence,
            ST_X(geometry) AS lon, ST_Y(geometry) AS lat
        FROM panoramax
        WHERE image IS NOT NULL AND captured_at IS NOT NULL
        """
    ).df()
    db.con.close()
    df["month"] = pd.to_datetime(df.captured_at, utc=True).dt.tz_convert(TIMEZONE).dt.month
    return df.drop(columns="captured_at").drop_duplicates("image")


def merge_group(group: pd.DataFrame, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Merge the palettes of the images in one hexagon, layer and month."""
    # equal weight per sequence, so that one capture run cannot set the colour
    n_per_seq = group.groupby("sequence", dropna=False).image.transform("nunique")
    weights = group.weight.to_numpy() / n_per_seq.to_numpy()
    return weighted_kmeans(group[["L", "a", "b"]].to_numpy(), weights, k=k, rng=rng)


def aggregate(colours: pd.DataFrame, res: int, k: int, min_images: int, seed: int, period: str) -> pd.DataFrame:
    """Build the hexagon palettes at one H3 resolution."""
    rng = np.random.default_rng(seed)
    colours = colours.assign(
        cell=[h3.latlng_to_cell(lat, lon, res) for lat, lon in zip(colours.lat, colours.lon)]
    )
    if period == "season":
        # DJF is 1, MAM 2, JJA 3 and SON 4
        colours = colours.assign(month=colours.month % 12 // 3 + 1)
    # month 0 is the whole year
    whole_year = colours.assign(month=0)
    if period == "rolling":
        # images count for the neighbouring months too
        colours = pd.concat([colours.assign(month=(colours.month + shift - 1) % 12 + 1) for shift in (-1, 0, 1)])
    colours = pd.concat([colours, whole_year], ignore_index=True)

    rows = []
    for (cell, layer, month), group in colours.groupby(["cell", "layer", "month"]):
        n_images = group.image.nunique()
        if n_images < min_images:
            continue
        centres, shares = merge_group(group, k, rng)
        base = {
            "res": res,
            "cell": cell,
            "layer": layer,
            "month": month,
            "n_images": n_images,
            "n_sequences": group.sequence.nunique(),
        }
        for rank, (lab, hexcol, share) in enumerate(zip(centres, lab_to_hex(centres), shares)):
            rows.append({**base, "rank": rank, "L": lab[0], "a": lab[1], "b": lab[2], "hex": hexcol, "weight": share})
    return pd.DataFrame(rows)


def to_web_json(palettes: pd.DataFrame) -> dict:
    """Nest the palettes as {res: {layer: {cell: {month: {n, s, p}}}}}."""
    out: dict = {}
    for (res, layer, cell, month), group in palettes.groupby(["res", "layer", "cell", "month"]):
        group = group.sort_values("rank")
        out.setdefault(str(res), {}).setdefault(layer, {}).setdefault(cell, {})[str(month)] = {
            "n": int(group.n_images.iloc[0]),
            "s": int(group.n_sequences.iloc[0]),
            "p": [[h, round(float(w), 3)] for h, w in zip(group.hex, group.weight)],
        }
    return out


def main():
    """Aggregate the image palettes into hexagon palettes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default="paris-colours")
    parser.add_argument("--palettes", type=Path, default=OUTPUT_DIR / "image_palettes")
    parser.add_argument("--res", default="8,9", help="H3 resolutions, comma separated")
    parser.add_argument("--k", type=int, default=5, help="colours per hexagon palette")
    parser.add_argument("--min-images", type=int, default=3, help="fewest images for a hexagon to get a palette")
    parser.add_argument("--period", choices=["month", "season", "rolling"], default="month", help="time bins (seasons are DJF, MAM, JJA, SON; rolling is each month with its neighbours)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # load the image palettes, without those that have no colour
    palettes = pd.read_parquet(args.palettes)
    palettes = palettes[palettes["rank"] >= 0]
    colours = palettes.merge(load_image_info(args.project), on="image", how="inner")
    print(f"{colours.image.nunique():,} images with a palette and a location")

    # aggregate
    result = pd.concat(
        [aggregate(colours, int(res), args.k, args.min_images, args.seed, args.period) for res in args.res.split(",")],
        ignore_index=True,
    )
    summary = result[result["rank"] == 0].groupby(["res", "layer", "month"]).cell.count().unstack("month")
    print(f"hexagons with a palette (columns are {'seasons' if args.period == 'season' else 'months'}, 0 is the whole year):")
    print(summary.to_string())

    # write out
    OUTPUT_DIR.mkdir(exist_ok=True)
    stem = "hex_palettes" if args.period == "month" else f"hex_palettes_{args.period}"
    result.to_parquet(OUTPUT_DIR / f"{stem}.parquet", index=False)
    with open(OUTPUT_DIR / f"{stem}.json", "w") as f:
        json.dump(to_web_json(result), f, separators=(",", ":"))
    print(f"written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
