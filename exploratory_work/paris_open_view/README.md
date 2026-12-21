# Sky view in Paris

An inverted view of Paris. How much of the sky can you see from street level? According to 360° photos taken there, from Panoramax.

> [!NOTE]
> This project was developed with assistance from Claude (Anthropic). All content has been reviewed and edited by the (human) author.


## Run

Run the steps below from the repository root, in the pixi environment
(`pixi shell --manifest-path exploratory_work/paris_open_view/pixi.toml`).

> [!TIP]
> [Install Pixi](https://pixi.prefix.dev/latest/installation/) package manager if you don't have it already.

The map uses the photos of the [paris_colours](../paris_colours/README.md) example, so follow its steps 1 to 3 first (fetch the metadata, sample it and download the images), in the `paris-colours` project. Then:

```bash
# 1. segmentation, fusing the labels that the measuring step checks (see below)
streetscapes segment-images maskformer --batch-size 4 --project paris-colours \
    --fuse-labels building --fuse-labels vegetation

# 2. measure the view of every complete 360° photo
python exploratory_work/paris_open_view/measure_views.py

# 3. build the map (the district boundaries are downloaded if they are missing)
python exploratory_work/paris_open_view/sky_map.py
```

## Outputs (in `output/`, not tracked)

- `views.parquet`: the shares of each class above the horizon, per photo.
- `sky_map.html`: the map, as a single file with the painting, photos and code inside.
- `arrondissements.geojson`: the district boundaries.

## Notes

- All years and times of year are pooled.
- `--fuse-labels` triggers a bug in transformers 5.27 that mixes up segments. Step 2 leaves out the photos where a fused label appears more than once. If you fused other labels, pass them with `--fused-labels`.
- Trees count as blocking the sky, which is debatable, and the effect will be weaker in winter.
- The sky painting (`sky_painting.jpeg`) was generated with Google Gemini (Nano Banana).

## Credits

- Photos by [Panoramax](https://panoramax.fr) contributors, hosted by
  [OpenStreetMap France](https://panoramax.openstreetmap.fr) and
  [MapComplete](https://panoramax.mapcomplete.org) (CC BY-SA 4.0), and
  [IGN](https://panoramax.ign.fr) (Licence Ouverte 2.0).
- Districts: [Ville de Paris](https://opendata.paris.fr) (ODbL).
- Base map: [OpenFreeMap](https://openfreemap.org), with data from [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors.
- Aerial photos: [IGN](https://geoservices.ign.fr) (Licence Ouverte 2.0).
- Painting: Google Gemini.
