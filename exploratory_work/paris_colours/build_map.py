"""Draw the colours of the trees and plants in Paris as a hexagon illustration, month by month."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from shapely import LineString, MultiLineString, Point, Polygon, box, get_parts, line_merge, union_all

from palette import lab_to_hex

HERE = Path(__file__).parent
OUTPUT_DIR = HERE / "output"
LAMBERT_93 = "EPSG:2154"
LAYER = "vegetation"

# brighten the dark, dull colours of street photos
TYPICAL_LIGHTNESS = 38
LIGHTNESS = 74
CONTRAST = 0.62
CHROMA = 2.1


def pastel(lab: np.ndarray) -> list[str]:
    """Turn CIELAB colours into pastel hex colours of the same hue."""
    out = np.array(lab, dtype=float)
    out[:, 0] = np.clip(LIGHTNESS + CONTRAST * (out[:, 0] - TYPICAL_LIGHTNESS), 30, 95)
    out[:, 1:] *= CHROMA
    return lab_to_hex(out)


def share_out(weights: np.ndarray, n: int) -> np.ndarray:
    """Divide n diamonds over the colours by weight (largest remainder)."""
    exact = np.asarray(weights) / np.sum(weights) * n
    counts = np.floor(exact).astype(int)
    counts[np.argsort(-(exact - counts))[: n - counts.sum()]] += 1
    return counts


SIDE = 20  # of a hexagon, in drawing units
N_DIAMONDS = 6  # per hexagon, out of 12 places
DIAMOND_SIZE = 0.74  # relative to its place

_angles = np.radians(np.arange(0, 360, 60))
CORNERS = np.column_stack([np.cos(_angles), np.sin(_angles)])

# merged into Paris Centre in 2020
CENTRE = (1, 2, 3, 4)

# districts south of the Seine, which are moved down to make room for the river
LEFT_BANK = (5, 6, 7, 13, 14, 15)
CHANNEL_WIDTH = 22
RIVER_GAP = CHANNEL_WIDTH - 0.5  # slightly narrower, so that the cut gives both banks an even edge

# rough course of the Seine outside the city (lon/lat, east to west)
SEINE_BEFORE = [(2.432, 48.792), (2.418, 48.803), (2.410, 48.815)]
SEINE_AFTER = [
    (2.252, 48.826), (2.238, 48.820), (2.224, 48.821), (2.214, 48.829), (2.212, 48.842),
    (2.214, 48.856), (2.219, 48.869), (2.230, 48.881), (2.246, 48.892), (2.262, 48.902),
]  # fmt: skip

# `to` is the place of the text relative to `at` (lon/lat)
CALLOUTS = [
    {"at": (2.247, 48.866), "text": "Bois de Boulogne", "to": (-60, -128)},
    {"at": (2.440, 48.833), "text": "Bois de Vincennes", "to": (45, 133)},
]

# `side` is where the name goes; the icons are in map_template.html
LANDMARKS = {
    "eiffel": {"at": (2.2998, 48.8526), "text": "Eiffel Tower", "side": "below"},  # nudged off the river
    "arc": {"at": (2.2950, 48.8738), "text": "Arc de Triomphe", "side": "below"},
    "sacre-coeur": {"at": (2.3431, 48.8867), "text": "Sacré-Cœur", "side": "below"},
    "louvre": {"at": (2.3358, 48.8625), "text": "Louvre", "side": "above"},
    "notre-dame": {"at": (2.3499, 48.8530), "text": "Notre-Dame", "side": "right"},
}


def upright_grid(cells: list[str]) -> tuple[np.ndarray, float]:
    """Move the H3 cells to an upright grid; return their centres and side in metres."""
    project = Transformer.from_crs("EPSG:4326", LAMBERT_93, always_xy=True)
    outlines = np.array([[project.transform(lon, lat) for lat, lon in h3.cell_to_boundary(c)] for c in cells])
    centres = outlines.mean(axis=1)

    # side of a regular hexagon of the same area
    x, y = outlines[..., 0], outlines[..., 1]
    area = 0.5 * np.abs((x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(axis=1)).mean()
    side = np.sqrt(2 * area / (3 * np.sqrt(3)))

    col, row = (g.ravel() for g in np.meshgrid(np.arange(-25, 26), np.arange(-25, 26)))
    grid = np.column_stack([1.5 * side * col, np.sqrt(3) * side * (row + 0.5 * (col % 2))])
    grid += centres.mean(axis=0)

    # find the grid offset with the fewest holes and loose hexagons, and then the smallest moves
    steps = np.linalg.norm(grid[:, None] - grid[None], axis=2)
    beside = (steps > 0) & (steps < 1.1 * np.sqrt(3) * side)
    best_score, best = (np.inf, np.inf), centres
    for dx in np.arange(16) / 16 * 3 * side:
        for dy in np.arange(16) / 16 * np.sqrt(3) * side:
            places = grid + [dx, dy]
            cost = ((centres[:, None] - places[None]) ** 2).sum(axis=2)
            i, j = linear_sum_assignment(cost)
            taken = np.isin(np.arange(len(grid)), j)
            neighbours = beside[:, taken].sum(axis=1)
            score = ((~taken & (neighbours == 6)).sum() + (taken & (neighbours < 2)).sum(), cost[i, j].sum())
            if score < best_score:
                best_score, best = score, places[j]
    moved = np.linalg.norm(best - centres, axis=1)
    print(f"{best_score[0]} holes or loose hexagons; moved by {np.median(moved):.0f} m (median), {moved.max():.0f} m at most")
    return best, side


def districts(centres: np.ndarray, boundary: Path) -> np.ndarray:
    """Return the nearest district of each hexagon."""
    shapes = gpd.read_file(boundary).to_crs(LAMBERT_93)
    points = gpd.points_from_xy(*centres.T)
    numbers = np.array([shapes.c_ar.iloc[shapes.distance(point).argmin()] for point in points])
    return np.where(np.isin(numbers, CENTRE), CENTRE[0], numbers)


def diamond_places() -> np.ndarray:
    """Return the 12 places for diamonds in a hexagon with sides of 1."""
    places = []
    for k in range(3):
        # 2 x 2 in each of the three rhombi of a hexagon
        u, v = CORNERS[2 * k], CORNERS[(2 * k + 2) % 6]
        for i in range(2):
            for j in range(2):
                ring = np.array([(i + a) * u + (j + b) * v for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]) / 2
                middle = ring.mean(axis=0)
                places.append(middle + DIAMOND_SIZE * (ring - middle))
    return np.array(places)


def borders(centres: np.ndarray, district: np.ndarray) -> str:
    """Return the hexagon edges between districts, as an SVG path."""
    edges = defaultdict(list)
    for centre, number in zip(centres, district):
        ring = centre + SIDE * CORNERS
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            key = tuple(sorted([tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int))]))
            edges[key].append((number, a, b))
    lines = [sides[0][1:] for sides in edges.values() if len(sides) == 2 and sides[0][0] != sides[1][0]]
    return "".join(f"M{a[0]:.1f} {a[1]:.1f}L{b[0]:.1f} {b[1]:.1f}" for a, b in lines)


def outline(shape) -> str:
    """Return the outlines of a (multi)polygon, as an SVG path."""
    rings = [ring for part in get_parts(shape) for ring in (part.exterior, *part.interiors)]
    return "".join("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in ring.coords[:-1]) + "Z" for ring in rings)


def smooth(line: np.ndarray) -> np.ndarray:
    """Round off the corners of a line (Chaikin's method), keeping its ends."""
    for _ in range(3):
        a, b = line[:-1], line[1:]
        cut = np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], axis=1).reshape(-1, 2)
        line = np.vstack([line[:1], cut, line[-1:]])
    return line


def split_line(centres: np.ndarray, left: np.ndarray) -> np.ndarray:
    """Return the hexagon edges between the two banks as one line, from east to west."""
    edges = []
    for centre in centres[left]:
        for k in range(6):
            a, b = centre + SIDE * CORNERS[k], centre + SIDE * CORNERS[(k + 1) % 6]
            across = a + b - centre
            if (np.linalg.norm(centres[~left] - across, axis=1) < 1).any():
                edges.append(np.round([a, b], 1))
    line = np.array(line_merge(MultiLineString(edges)).coords)
    return line if line[0, 0] > line[-1, 0] else line[::-1]


def points(ring: np.ndarray) -> str:
    """Format a ring for the `points` attribute of an SVG polygon."""
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in ring)


def landmark_area(mark: dict) -> Polygon:
    """Return the area around an icon and its name to keep free of labels."""
    x, y = mark["at"]
    width = 6 * len(mark["text"])  # approximate
    left, top = {"below": (-width / 2, 2), "above": (-width / 2, -32), "right": (14, -14)}[mark["side"]]
    name = box(x + left, y + top, x + left + width, y + top + 12)
    return union_all([box(x - 14, y - 28, x + 14, y), name]).buffer(10)


def build_shapes(cells: list[str], boundary: Path) -> dict:
    """Lay out everything that stays the same through the year."""
    centres, side = upright_grid(cells)
    district = districts(centres, boundary)

    # metres to drawing units (y runs down)
    origin = np.array([centres[:, 0].min(), centres[:, 1].max()])

    def draw(xy):
        return (np.asarray(xy) - origin) * [1, -1] / side * SIDE

    drawn = draw(centres)
    project = Transformer.from_crs("EPSG:4326", LAMBERT_93, always_xy=True)

    # run the river between the banks, smooth outside the city only
    left = np.isin(district, LEFT_BANK)
    middle = split_line(drawn, left)
    before, after = (np.array([draw(project.transform(*p)) for p in part]) for part in (SEINE_BEFORE, SEINE_AFTER))
    # the first point would put a kink in the river
    middle = middle[1:] + [0, RIVER_GAP / 2]
    river = np.vstack([smooth(np.vstack([before, middle[:1]])), middle, smooth(np.vstack([middle[-1:], after]))])
    channel = LineString(river).buffer(CHANNEL_WIDTH / 2, join_style="mitre")

    def place(lonlat):
        """Return where a place lies in the drawing, moved along with its bank."""
        xy = draw(project.transform(*lonlat))
        return xy + [0, RIVER_GAP * left[np.linalg.norm(unsplit - xy, axis=1).argmin()]]

    unsplit = drawn
    drawn = drawn + np.outer(left, [0, RIVER_GAP])

    # cut out the channel, and remove the spikes and slivers of land that this leaves
    banks = [union_all([Polygon(c + SIDE * CORNERS).buffer(0.1) for c in drawn[side]]) for side in (left, ~left)]
    land = union_all([bank.difference(channel) for bank in banks])
    parts = get_parts(land.buffer(-4, join_style="mitre").buffer(4, join_style="mitre"))
    land = union_all([part for part in parts if part.area >= 0.5 * SIDE**2])

    places = diamond_places() * SIDE
    hexagons = []
    for cell, centre in zip(cells, drawn):
        # random but fixed places
        picked = np.random.default_rng(int(cell, 16) % 2**32).permutation(12)[:N_DIAMONDS]
        hexagons.append(
            {"h": points(centre + SIDE * CORNERS), "d": [points(centre + places[i]) for i in picked]}
        )

    landmarks = {
        name: {**mark, "at": place(mark["at"]).round(1).tolist()}
        for name, mark in LANDMARKS.items()
    }
    callouts = []
    for note in CALLOUTS:
        at = place(note["at"])
        callouts.append({**note, "at": at.round(1).tolist(), "to": (at + note["to"]).round(1).tolist()})

    # label the most central free hexagon of each district
    drawn_over = union_all(
        [LineString([c["at"], c["to"]]).buffer(14) for c in callouts]
        + [landmark_area(mark) for mark in landmarks.values()]
    )
    labels = []
    for number in np.unique(district):
        own = drawn[district == number]
        free = own[[not drawn_over.contains(Point(p)) for p in own]]
        x, y = free[np.linalg.norm(free - own.mean(axis=0), axis=1).argmin()]
        labels.append([round(x, 1), round(y, 1), "Centre" if number == CENTRE[0] else f"{number}e"])

    return {
        "hexagons": hexagons,
        "borders": borders(drawn, district),
        "river": points(river),
        "land": outline(land),
        "bend": max(smooth(after), key=lambda p: p[1]).round(1).tolist(),
        "labels": labels,
        "callouts": callouts,
        "landmarks": landmarks,
        "size": (drawn.max(axis=0)).round(1).tolist(),
    }


def hexagon_entry(group: pd.DataFrame) -> dict:
    """Return the colours of one hexagon in one month."""
    lab = group[["L", "a", "b"]].to_numpy()
    weights = group.weight.to_numpy()
    colours = pastel(lab)
    return {
        "n": int(group.n_images.iloc[0]),
        "fill": pastel(np.average(lab, axis=0, weights=weights)[None])[0],
        "diamonds": [colours[i] for i in np.repeat(np.arange(len(lab)), share_out(weights, N_DIAMONDS))],
    }


def build_months(df: pd.DataFrame, cells: list[str]) -> dict:
    """Return the colours of every hexagon and of the whole city, per month."""
    index = {cell: i for i, cell in enumerate(cells)}
    months = {}
    for month, part in df.groupby("month"):
        mean = np.average(part[["L", "a", "b"]], axis=0, weights=part.weight)
        months[month] = {
            "hexagons": {index[cell]: hexagon_entry(group) for cell, group in part.groupby("cell")},
            "city": pastel(mean[None])[0],
        }
    return months


def main():
    """Write the page."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--palettes", type=Path, default=OUTPUT_DIR / "hex_palettes_rolling.parquet")
    parser.add_argument("--boundary", type=Path, default=OUTPUT_DIR / "arrondissements.geojson")
    parser.add_argument("--res", type=int, default=8)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "paris_colours_map.html")
    args = parser.parse_args()

    df = pd.read_parquet(args.palettes)
    df = df[(df.res == args.res) & (df.month > 0) & (df.layer == LAYER)]
    cells = sorted(df.cell.unique())
    data = {
        "shapes": build_shapes(cells, args.boundary),
        "months": build_months(df, cells),
    }

    page = (HERE / "map_template.html").read_text()
    args.out.write_text(page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    print(f"written to {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
