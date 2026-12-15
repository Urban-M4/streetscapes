# The colours of Paris through the year

A hexagon map of the colours of trees and plants in Paris, month by month, from
Panoramax street images.

## Run order

Run from the repository root, in the pixi environment (`pixi install`, then `pixi shell`).

```bash
# 1. fetch the metadata (if it warns about the API cap, use a smaller --tile-size)
streetscapes fetch-metadata panoramax 2.224 48.815 2.470 48.903 \
    --tile-size 0.01 --images-per-tile 0 --daytime-only --project paris-meta

# 2. sample it evenly over space and months (--dry-run only prints a summary)
python exploratory_work/paris_colours/sample_metadata.py --per-cell 10

# 3. download the images (rerun to fetch any that failed)
streetscapes download-images panoramax --project paris-colours

# 4. segment them; this prints the run ID (don't use --fuse-labels, see below)
streetscapes segment-images maskformer --batch-size 4 --project paris-colours

# 5. extract a colour palette per image (resumes if interrupted)
python exploratory_work/paris_colours/extract_colours.py --run <RUN_ID>

# 6. merge the palettes per hexagon and rolling three-month window
python exploratory_work/paris_colours/aggregate_hexes.py --period rolling

# 7. build the map
python exploratory_work/paris_colours/build_map.py
```

Step 7 also needs the district boundaries in `output/arrondissements.geojson`.
`preview_palettes.py` draws a visual check of step 5.

## Outputs (in `output/`, not tracked)

- `image_palettes/`: CIELAB colours and their shares, per image and layer.
- `hex_palettes*.parquet` and `.json`: the same per hexagon, layer and period. Month 0 is
  the whole year.
- `paris_colours_map.html`: the map, as a single file. Only its font is loaded from the internet.

## Notes

- All years are pooled.
- The map was made from the ~2048 px versions of the images (`thumb_large_url`). Step 3
  downloads them at full resolution, which takes far more space.
- Every capture sequence has the same weight within a hexagon and month.
- On the map, colours are brightened, hexagons are moved by up to ~500 m, and the Seine is
  only sketched outside the city.
- `--fuse-labels` triggers a bug in transformers 5.27 that mixes up segments.
  `extract_colours.py` skips the affected images; for a run without the option, set its
  `FUSED_LABELS` to `()`.
