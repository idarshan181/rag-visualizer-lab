from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)  # numpy fields make generated == raise; compare by identity
class Basis:
    mean: np.ndarray  # (d,) centre of the fitted vectors
    components: np.ndarray  # (2, d) the two axes of most spread
    explained_variance: list[float]  # share of total variance per axis


def fit(vectors) -> Basis | None:
    x = np.asarray(vectors, dtype=float)
    if len(x) < 3:  # 2 points always fit a line; a 2D map needs 3
        return None
    mean = x.mean(axis=0)
    # Centre first: PCA measures spread around the mean, not distance from the origin.
    # Rows of vt are unit axes sorted by spread (s, largest first); full_matrices=False skips the unused 384x384 part.
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    # So the first two rows are the map's x and y axes.
    comps = vt[:2]
    # An SVD axis and its negation are equally valid; pin the sign: flip each axis so its largest-magnitude weight is positive.
    # Weights within 1e-6 of the max count as tied (first wins), so round-off cannot change which one is picked.
    mag = np.abs(comps)
    top = (mag >= mag.max(axis=1, keepdims=True) - 1e-6).argmax(axis=1)
    # Pick that weight per row, then multiply the whole row by its sign.
    comps = comps * np.sign(comps[np.arange(2), top])[:, None]
    # Variance is proportional to s squared. Identical vectors leave s near 1e-16 (the mean is rounded), not 0,
    # so test the input for no spread instead of s; this also avoids 0/0.
    total = float((s**2).sum())
    ev = [0.0, 0.0] if total == 0 or np.allclose(x, x[0]) else [float(e) for e in s[:2] ** 2 / total]
    return Basis(mean, comps, ev)


def project(basis: Basis, vectors) -> list[tuple[float, float]]:
    # Same mean and axes as fit, so a query lands on the same map as the chunks.
    xy = (np.asarray(vectors, dtype=float) - basis.mean) @ basis.components.T
    return [(float(a), float(b)) for a, b in xy]
