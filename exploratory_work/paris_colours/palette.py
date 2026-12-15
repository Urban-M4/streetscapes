"""Colour palette helpers for the Paris colour map."""

import numpy as np
from skimage.color import lab2rgb, rgb2lab


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert N x 3 sRGB pixels (uint8) to CIELAB."""
    return rgb2lab(rgb.reshape(-1, 1, 3).astype(np.float64) / 255.0).reshape(-1, 3)


def lab_to_hex(lab: np.ndarray) -> list[str]:
    """Convert N x 3 CIELAB colours to sRGB hex strings."""
    rgb = lab2rgb(np.asarray(lab, dtype=np.float64).reshape(-1, 1, 3)).reshape(-1, 3)
    rgb = np.round(np.clip(rgb, 0, 1) * 255).astype(int)
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb]


# CIELAB limits of the pixels to keep (b is negative for blue)
MIN_L = 15  # deep shadow
VEGETATION_MAX_L = 75  # bright sky through the foliage
VEGETATION_MAX_BLUE = 0  # blue sky through the foliage
BUILDING_MAX_BLUE = -20  # sky mirrored in glass; loose, as shaded facades are bluish too


def keep_pixels(lab: np.ndarray, layer: str) -> np.ndarray:
    """Return a mask of the CIELAB pixels that are not shadow or sky."""
    L, b = lab[:, 0], lab[:, 2]
    keep = L >= MIN_L
    if layer == "vegetation":
        keep &= (L <= VEGETATION_MAX_L) & (b >= VEGETATION_MAX_BLUE)
    elif layer == "building":
        keep &= b >= BUILDING_MAX_BLUE
    return keep


def _kmeans_pp_init(
    points: np.ndarray, weights: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Pick k starting centres with weighted k-means++."""
    p = weights / weights.sum()
    centres = [points[rng.choice(len(points), p=p)]]
    d2 = ((points - centres[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        score = weights * d2
        if score.sum() == 0:
            break
        centres.append(points[rng.choice(len(points), p=score / score.sum())])
        d2 = np.minimum(d2, ((points - centres[-1]) ** 2).sum(axis=1))
    return np.array(centres)


def weighted_kmeans(
    points: np.ndarray,
    weights: np.ndarray | None = None,
    k: int = 5,
    rng: np.random.Generator | None = None,
    n_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster weighted points into at most k colours, heaviest first."""
    rng = rng or np.random.default_rng(0)
    points = np.asarray(points, dtype=np.float64)
    weights = np.ones(len(points)) if weights is None else np.asarray(weights, float)

    keep = weights > 0
    points, weights = points[keep], weights[keep]
    if len(points) == 0:
        return np.empty((0, points.shape[1])), np.empty(0)

    centres = _kmeans_pp_init(points, weights, min(k, len(points)), rng)
    for _ in range(n_iter):
        d2 = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        nearest = d2.argmin(axis=1)

        totals = np.bincount(nearest, weights=weights, minlength=len(centres))
        sums = np.stack(
            [np.bincount(nearest, weights=weights * points[:, i], minlength=len(centres)) for i in range(points.shape[1])],
            axis=1,
        )
        filled = totals > 0
        new_centres = sums[filled] / totals[filled, None]
        converged = filled.all() and np.allclose(new_centres, centres, atol=1e-3)
        centres = new_centres
        if converged:
            break

    # recompute the shares, as empty clusters may have been dropped
    d2 = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    shares = np.bincount(d2.argmin(axis=1), weights=weights, minlength=len(centres))
    order = np.argsort(-shares)
    centres, shares = centres[order], shares[order]
    keep = shares > 0
    return centres[keep], shares[keep] / shares[keep].sum()
