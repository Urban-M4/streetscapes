# The colours of Paris through the year

A hexagon-style map of the colours of trees and plants in Paris, month by month, from
Panoramax street images.

> [!NOTE]
> This project was developed with assistance from Claude (Anthropic). All content has been reviewed and edited by the (human) author.


## Run

Run the steps below from the repository root, in the pixi environment
(`pixi shell --manifest-path exploratory_work/paris_colours/pixi.toml`).

> [!TIP]
> [Install Pixi](https://pixi.prefix.dev/latest/installation/) package manager if you don't have it already.

```bash
# 0. download the district boundaries
mkdir -p exploratory_work/paris_colours/output
curl -L -o exploratory_work/paris_colours/output/arrondissements.geojson \
    https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/arrondissements/exports/geojson

# 1. fetch metadata
streetscapes fetch-metadata panoramax 2.224 48.815 2.470 48.903 \
    --tile-size 0.01 --images-per-tile 0 --daytime-only --project paris-meta

# 2. sample evenly over space and months (--dry-run only prints a summary)
python exploratory_work/paris_colours/sample_metadata.py --per-cell 5 --h3-res 8 \
    --boundary exploratory_work/paris_colours/output/arrondissements.geojson

# 3. download the images (rerun to fetch any that failed)
streetscapes download-images panoramax --project paris-colours

# 4. segmentation (don't use --fuse-labels, see below)
streetscapes segment-images maskformer --batch-size 4 --project paris-colours

# 5. extract a colour palette per image (resumes if interrupted)
python exploratory_work/paris_colours/extract_colours.py --run <RUN_ID>

# 6. merge the palettes per hexagon and rolling three-month window
python exploratory_work/paris_colours/aggregate_hexes.py --period rolling

# 7. build the map
python exploratory_work/paris_colours/build_map.py
```

## The extraction

![A street photo, its building and vegetation masks, and the two palettes](example_palettes.jpg)

Step 4 finds the buildings (pink) and the vegetation (green) in each photo. Step 5 leaves out
shadow and sky (yellow), and reduces what remains to five colours, sized by their share. The
map uses the vegetation palettes (but other palettes, buildings etc., are available and could be used for other visualisations!).

The example above is made using with the `preview_palettes.py` script.

*Photo: [overflorian via Panoramax](https://panoramax.openstreetmap.fr/#focus=pic&pic=09d33b9c-0f4e-44b9-a499-33f165449714),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Resized, with masks and palettes added;
the result is under the same licence.*

## Outputs (in `output/`, not tracked)

- `image_palettes/`: CIELAB colours and their shares, per image and layer.
- `hex_palettes*.parquet`: the same per hexagon, layer and period. Month 0 is
  the whole year.
- `paris_colours_map.html`: the map, as a single file. Only its font is loaded from the internet.

## Notes

- All years are pooled.
- The map produced in this example was made from the ~2048 px versions of the images (`thumb_large_url`). Step 3
  downloads them at full resolution by default, which would take far more space.
- On the map, colours are brightened.
- `--fuse-labels` triggers a bug in transformers 5.27 that mixes up segments.
  If you did use it, pass the same labels to step 5 (e.g. `--fused-labels building,vegetation`) to skip the
  affected images.

## Credits

- Colours extracted from photos by [Panoramax](https://panoramax.fr) contributors, hosted by
  [OpenStreetMap France](https://panoramax.openstreetmap.fr) and
  [MapComplete](https://panoramax.mapcomplete.org) (CC BY-SA 4.0), and
  [IGN](https://panoramax.ign.fr) (Licence Ouverte 2.0).
- Districts: [Ville de Paris](https://opendata.paris.fr) (ODbL).
- Outline of France: [Natural Earth](https://www.naturalearthdata.com) (public domain).
