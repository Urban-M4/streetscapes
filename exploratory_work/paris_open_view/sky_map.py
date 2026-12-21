"""Build a map of Paris where a painted sky fades wherever street photos see little sky.

The painting starts whole over the city. As the 360° photos are added, it fades where
the streets are enclosed and turns richer where they are open. Areas too far from any
photo are hatched. The page does the fading itself, on a canvas the size of the
cropped painting.
"""

import base64
import io
import json
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
import shapely
from affine import Affine
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

HERE = Path(__file__).parent
VIEWS = HERE / "output" / "views.parquet"
BOUNDARY = HERE / "output" / "arrondissements.geojson"
BOUNDARY_URL = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/arrondissements/exports/geojson"
PAINTING = HERE / "sky_painting.jpeg"
TEMPLATE = HERE / "sky_map_template.html"
OUTPUT = HERE / "output" / "sky_map.html"
BASEMAP_STYLE = "https://tiles.openfreemap.org/styles/positron"
# IGN aerial photos, for a second page with the same sky over them
SATELLITE_OUTPUT = HERE / "output" / "sky_map_satellite.html"
# white names with a dark outline, which read on both the photos and the painting
LABEL_PAINT = {
    "text-color": "white",
    "text-halo-color": "rgba(0, 0, 0, 0.75)",
    "text-halo-width": 1.2,
}
SATELLITE_STYLE = dict(
    version=8,
    glyphs="https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
    sources=dict(
        satellite=dict(
            type="raster",
            tiles=[
                "https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile"
                "&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS&STYLE=normal"
                "&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}"
                "&FORMAT=image/jpeg"
            ],
            tileSize=256,
            maxzoom=19,
            attribution='Aerial photos: <a href="https://geoservices.ign.fr">IGN</a>'
            " (Licence Ouverte 2.0)",
        ),
        names=dict(type="vector", url="https://tiles.openfreemap.org/planet"),
    ),
    layers=[
        dict(id="satellite", type="raster", source="satellite"),
        {
            "id": "river-names",
            "type": "symbol",
            "source": "names",
            "source-layer": "waterway",
            "filter": ["==", ["get", "class"], "river"],
            "layout": {
                "symbol-placement": "line",
                "text-field": ["get", "name"],
                "text-font": ["Noto Sans Italic"],
                "text-size": 13,
            },
            "paint": LABEL_PAINT,
        },
        {
            "id": "street-names",
            "type": "symbol",
            "source": "names",
            "source-layer": "transportation_name",
            "minzoom": 14,
            "layout": {
                "symbol-placement": "line",
                "text-field": ["get", "name"],
                "text-font": ["Noto Sans Regular"],
                "text-size": ["interpolate", ["linear"], ["zoom"], 14, 10, 17, 13],
            },
            "paint": LABEL_PAINT,
        },
        *[
            {
                "id": f"place-names-{zoom}",
                "type": "symbol",
                "source": "names",
                "source-layer": "place",
                "minzoom": zoom,
                "filter": ["in", ["get", "class"], ["literal", classes]],
                "layout": {
                    "text-field": ["get", "name"],
                    "text-font": ["Noto Sans Regular"],
                    "text-size": ["interpolate", ["linear"], ["zoom"], 11, 10, 15, 13],
                },
                "paint": LABEL_PAINT,
            }
            # no districts (OSM "suburb"), and neighbourhoods only once zoomed in
            for zoom, classes in [
                (0, ["city", "town"]),
                (14, ["quarter", "neighbourhood"]),
            ]
        ],
    ],
)
# put inside the page, as some networks and previews block scripts from elsewhere
MAPLIBRE = "https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl"

# averaged sky shares at which the painting is faintest and whole, and turns richer
SKY_FROM, SKY_TO = 0.22, 0.45
VIVID_FROM, VIVID_TO = 0.38, 0.52
SATURATION, CONTRAST = 1.6, 1.15  # of the richer copy
FAINTEST = 0.08  # how much of the painting is left where the streets are most enclosed
SPREAD = 250  # metres over which each photo counts, as a Gaussian's standard deviation
COVERAGE = (0.03, 0.15)  # summed photo weights over which an area becomes judged
NO_PHOTO_REACH = 275  # metres from the nearest photo beyond which an area is hatched
WASH, HATCH = (243, 239, 235), (192, 148, 128)
PHOTOS_PER_SECOND = 80
SEED = 1


def webp(pixels: np.ndarray) -> str:
    """Encode an image as a WebP data URI."""
    buffer = io.BytesIO()
    image = Image.fromarray(pixels.round().clip(0, 255).astype(np.uint8))
    image.save(buffer, format="WEBP", quality=90)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()


def geojson(geometry: shapely.Geometry) -> dict:
    """Return a Web Mercator geometry as GeoJSON in longitude and latitude."""
    return json.loads(gpd.GeoSeries([geometry], crs=3857).to_crs(4326).to_json())


def main():
    """Crop the painting to the city, prepare the photos, and write the page."""
    # photos, dropping tunnels and the odd all-sky misfire, in a random order
    views = pd.read_parquet(VIEWS)
    views = views[(views.tunnel < 0.05) & (views.sky < 0.97)]
    views = views.sample(frac=1, random_state=SEED)
    # the districts don't quite meet in places, so close the slivers between them
    if not BOUNDARY.exists():
        BOUNDARY.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(BOUNDARY_URL, BOUNDARY)
    city = gpd.read_file(BOUNDARY).to_crs(3857).union_all().buffer(5).buffer(-5)
    # Web Mercator stretches distances by 1 / cos(latitude)
    stretch = 1 / np.cos(np.radians(views.lat.mean()))

    # crop the painting about its middle to the city's proportions
    west, south, east, north = city.bounds
    painting = Image.open(PAINTING).convert("RGB")
    aspect = (east - west) / (north - south)
    width = min(painting.width, round(painting.height * aspect))
    height = min(painting.height, round(painting.width / aspect))
    left, top = (painting.width - width) // 2, (painting.height - height) // 2
    crop = painting.crop((left, top, left + width, top + height))
    rgb = np.array(crop).astype(float)
    size = (east - west) / width
    transform = Affine(size, 0, west, 0, -size, north)
    inside = rasterio.features.rasterize([city], (height, width), transform=transform)
    grey = (rgb @ [0.3, 0.59, 0.11])[..., None]
    vivid = ((grey + (rgb - grey) * SATURATION) - 128) * CONTRAST + 128

    # photos in pixels, and the areas too far from any of them
    points = gpd.GeoSeries(gpd.points_from_xy(views.lon, views.lat), crs=4326)
    points = points.to_crs(3857)
    x, y = ((points.x - west) / size).to_numpy(), ((north - points.y) / size).to_numpy()
    no_photo = np.ones((height, width), dtype=bool)
    no_photo[y.astype(int).clip(0, height - 1), x.astype(int).clip(0, width - 1)] = 0
    far = distance_transform_edt(no_photo) * size / stretch > NO_PHOTO_REACH
    shapes = rasterio.features.shapes(far.astype(np.uint8), far, transform=transform)
    no_photos = shapely.union_all([shapely.geometry.shape(s) for s, _ in shapes])
    no_photos = no_photos.buffer(2 * size).buffer(-2 * size).simplify(size / 2)

    # corners clockwise from top left, as MapLibre wants them
    xs = [west, west + width * size] * 2
    ys = [north] * 2 + [north - height * size] * 2
    corners = gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=3857).to_crs(4326)
    config = dict(
        corners=[[round(p.x, 6), round(p.y, 6)] for p in corners.iloc[[0, 1, 3, 2]]],
        width=width,
        height=height,
        painting=webp(np.dstack([rgb, 255 * gaussian_filter(inside * 1.0, 0.7)])),
        vivid=webp(vivid),
        boundary=geojson(city.boundary.simplify(size / 2)),
        noPhotos=geojson(no_photos.intersection(city)),
        spread=SPREAD * stretch / size,
        photos=[
            [round(a, 1), round(b, 1), round(s, 3), round(lon, 6), round(lat, 6), i]
            for a, b, s, lon, lat, i in zip(
                x, y, views.sky, views.lon, views.lat, views.id
            )
        ],
        look=dict(
            skyFrom=SKY_FROM,
            skyTo=SKY_TO,
            vividFrom=VIVID_FROM,
            vividTo=VIVID_TO,
            faintest=FAINTEST,
            coverage=COVERAGE,
            spreadMetres=SPREAD,
            reach=NO_PHOTO_REACH,
            wash=WASH,
            hatch=HATCH,
            perSecond=PHOTOS_PER_SECOND,
        ),
    )
    template = TEMPLATE.read_text()
    for kind in ("css", "js"):
        with urllib.request.urlopen(f"{MAPLIBRE}.{kind}") as response:
            library = response.read().decode()
        template = template.replace(f"/* MAPLIBRE {kind.upper()} */", library)

    # one page per base map, with yellow dots that stand out against roofs
    # and, for the legend, a tile of central Paris as the satellite page's enclosed key
    tile = SATELLITE_STYLE["sources"]["satellite"]["tiles"][0]
    central = tile.replace("{z}", "15").replace("{y}", "11273").replace("{x}", "16598")
    pages = [
        (
            OUTPUT,
            dict(colour="rgb(20, 30, 60)", opacity=0.6, outline=0),
            BASEMAP_STYLE,
            None,
        ),
        (
            SATELLITE_OUTPUT,
            dict(colour="rgb(255, 214, 10)", opacity=1, outline=1.5),
            SATELLITE_STYLE,
            central,
        ),
    ]
    for output, dots, style, enclosed_key in pages:
        config.update(style=style, dots=dots, enclosedKey=enclosed_key)
        data = f"const CONFIG = {json.dumps(config, separators=(',', ':'))};"
        output.write_text(template.replace("/* CONFIG */", data))
        size_mb = output.stat().st_size / 1e6
        print(f"{len(views)} photos -> {output} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
