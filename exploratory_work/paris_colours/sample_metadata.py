"""Sample Panoramax metadata evenly over space and months of the year."""

import argparse
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import shapely

from streetscapes.project import Project
from streetscapes.utils.db_access import open_project

TIMEZONE = "Europe/Paris"


def load_metadata(project: str) -> pd.DataFrame:
    """Load the Panoramax metadata of a project, with lon/lat columns."""
    db = open_project(project, read_only=True)

    # `ingest_metadata` expects the geometry as WKT
    df = db.con.sql(
        """
        SELECT * EXCLUDE (geometry, creator, id),
            CAST(id AS VARCHAR) AS id,
            CAST(creator AS VARCHAR) AS creator,
            ST_AsText(geometry) AS geometry,
            ST_X(geometry) AS lon,
            ST_Y(geometry) AS lat
        FROM panoramax
        WHERE captured_at IS NOT NULL
        """
    ).df()
    db.con.close()
    return df


def clip(df: pd.DataFrame, boundary: Path | None, min_year: int) -> pd.DataFrame:
    """Drop pictures outside the boundary or with implausibly early timestamps."""
    # e.g. 1970, from cameras with an unset clock
    df = df[df.captured_at.dt.year >= min_year]
    if boundary is not None:
        area = gpd.read_file(boundary).to_crs("EPSG:4326").union_all()
        df = df[shapely.contains_xy(area, df.lon.to_numpy(), df.lat.to_numpy())]
    return df


def sample(df: pd.DataFrame, per_cell: int, res: int, seed: int) -> pd.DataFrame:
    """Keep at most `per_cell` pictures per H3 cell and month, spread over sequences."""
    rng = np.random.default_rng(seed)

    df = df.assign(
        cell=[h3.latlng_to_cell(lat, lon, res) for lat, lon in zip(df.lat, df.lon)],
        month=df.captured_at.dt.tz_convert(TIMEZONE).dt.month,
        _r=rng.random(len(df)),
    )

    # take pictures round-robin across sequences, so that no single one fills the quota
    df = df.sort_values("_r")
    df["_seq_rank"] = df.groupby(["cell", "month", "sequence"], dropna=False).cumcount()
    df = df.sort_values(["cell", "month", "_seq_rank", "_r"])
    return df.groupby(["cell", "month"]).head(per_cell).drop(columns=["_r", "_seq_rank"])


def summarise(full: pd.DataFrame, sampled: pd.DataFrame):
    """Print how the sample is spread over months and cells."""
    print(f"metadata: {len(full):,} pictures, sample: {len(sampled):,} pictures")
    print(f"cells with any picture: {sampled.cell.nunique():,}")
    per_month = pd.DataFrame(
        {
            "all": full.captured_at.dt.tz_convert(TIMEZONE).dt.month.value_counts(),
            "sample": sampled.month.value_counts(),
            "cells": sampled.groupby("month").cell.nunique(),
        }
    ).sort_index()
    print(per_month.to_string())
    print(f"years: {full.captured_at.dt.year.value_counts().sort_index().to_dict()}")


def main():
    """Sample the metadata of one project into another."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-project", default="paris-meta")
    parser.add_argument("--target-project", default="paris-colours")
    parser.add_argument("--per-cell", type=int, default=10, help="pictures per cell and month")
    parser.add_argument("--h3-res", type=int, default=9, help="H3 resolution of the sampling cells")
    parser.add_argument("--boundary", type=Path, default=None, help="vector file of the area to keep (e.g. the arrondissements)")
    parser.add_argument("--min-year", type=int, default=2014, help="drop pictures captured before this year")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="only print the summary")
    args = parser.parse_args()

    full = clip(load_metadata(args.source_project), args.boundary, args.min_year)
    sampled = sample(full, args.per_cell, args.h3_res, args.seed)
    summarise(full, sampled)
    if args.dry_run:
        return

    # ingest the sample
    proj = Project(args.target_project)
    columns = list(proj.schema("panoramax"))
    proj.ingest_metadata(sampled[columns], "panoramax")
    n = proj._con.con.sql("SELECT COUNT(*) FROM panoramax").fetchone()[0]
    print(f"'{args.target_project}' now holds {n:,} Panoramax pictures")


if __name__ == "__main__":
    main()
