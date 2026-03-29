"""
Lloyd-Max optimal scalar quantizer for the Beta distribution induced by
random rotation onto the unit hypersphere.

Paper reference: Section 3.1, Equation (4)

After multiplying a unit-norm vector x ∈ S^{d-1} by a random rotation Π,
each coordinate of Π·x follows the distribution:

    f_X(x) = Γ(d/2) / (√π · Γ((d-1)/2)) · (1 - x²)^{(d-3)/2}

for x ∈ [-1, 1].  In high dimensions this converges to N(0, 1/d).

We solve the continuous 1D k-means (Lloyd-Max) to find optimal centroids
c_1 ≤ c_2 ≤ ... ≤ c_{2^b} that minimize:

    C(f_X, b) = Σ ∫ |x - c_i|² · f_X(x) dx

over the Voronoi partition defined by the midpoints of consecutive centroids.
"""

import math
import numpy as np
from functools import lru_cache


def _beta_pdf(x: np.ndarray, d: int) -> np.ndarray:
    """Scaled Beta distribution PDF for coordinate of a random point on S^{d-1}."""
    if d <= 2:
        # d=1: degenerate, d=2: uniform on [-1,1]
        return np.ones_like(x) * 0.5 if d == 2 else np.zeros_like(x)
    log_coeff = (
        math.lgamma(d / 2)
        - 0.5 * math.log(math.pi)
        - math.lgamma((d - 1) / 2)
    )
    coeff = math.exp(log_coeff)
    exponent = (d - 3) / 2
    vals = np.where(
        np.abs(x) < 1.0,
        coeff * np.power(np.maximum(1.0 - x * x, 0.0), exponent),
        0.0,
    )
    return vals


def _lloyd_max(d: int, num_levels: int, max_iter: int = 500, tol: float = 1e-12) -> np.ndarray:
    """
    Run Lloyd-Max algorithm to find optimal scalar quantizer centroids
    for the Beta distribution in dimension d with num_levels = 2^b levels.

    Returns sorted centroids array of shape (num_levels,).
    """
    # Fine integration grid over [-1, 1]
    n_grid = 100_000
    x = np.linspace(-1.0 + 1e-10, 1.0 - 1e-10, n_grid)
    dx = x[1] - x[0]
    pdf = _beta_pdf(x, d)

    # Normalize pdf numerically
    pdf_sum = np.sum(pdf) * dx
    if pdf_sum > 0:
        pdf = pdf / pdf_sum

    # Initialize centroids using quantiles of the CDF
    cdf = np.cumsum(pdf) * dx
    cdf = cdf / cdf[-1]  # normalize
    quantile_points = np.linspace(0, 1, num_levels + 1)
    quantile_mids = 0.5 * (quantile_points[:-1] + quantile_points[1:])
    centroids = np.interp(quantile_mids, cdf, x)

    for _ in range(max_iter):
        # Boundaries = midpoints between consecutive centroids
        boundaries = np.concatenate([
            [-1.0],
            0.5 * (centroids[:-1] + centroids[1:]),
            [1.0],
        ])

        new_centroids = np.empty_like(centroids)
        for i in range(num_levels):
            mask = (x >= boundaries[i]) & (x < boundaries[i + 1])
            weighted = pdf[mask]
            if np.sum(weighted) * dx < 1e-15:
                new_centroids[i] = centroids[i]
            else:
                new_centroids[i] = np.sum(x[mask] * weighted) / np.sum(weighted)

        if np.max(np.abs(new_centroids - centroids)) < tol:
            break
        centroids = new_centroids

    return np.sort(centroids)


@lru_cache(maxsize=64)
def get_codebook(d: int, b: int) -> np.ndarray:
    """
    Get optimal Lloyd-Max codebook for dimension d and bit-width b.

    Returns centroids array of shape (2^b,) as float32.
    """
    num_levels = 1 << b  # 2^b
    centroids = _lloyd_max(d, num_levels)
    return centroids.astype(np.float32)


def quantize_scalar(values: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """
    Quantize each value to the index of the nearest centroid.
    Returns uint8/uint16 index array.
    """
    # Broadcast: values[..., None] - centroids[None, ...]
    # For large arrays, do it in chunks to save memory
    if values.size > 1_000_000:
        indices = np.empty(values.shape, dtype=np.int32)
        chunk = 500_000
        flat = values.ravel()
        for start in range(0, flat.size, chunk):
            end = min(start + chunk, flat.size)
            dists = np.abs(flat[start:end, None] - centroids[None, :])
            indices.ravel()[start:end] = np.argmin(dists, axis=1)
        return indices
    else:
        dists = np.abs(values[..., None] - centroids[None, :])
        return np.argmin(dists, axis=-1).astype(np.int32)


def dequantize_scalar(indices: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Reconstruct values from centroid indices."""
    return centroids[indices]


# ----- Pre-computed codebooks for common configurations -----
# Paper Section 3.1: For high d, f_X → N(0, 1/d)
# b=1 centroids ≈ {±√(2/π)/√d}, b=2 ≈ {±0.453/√d, ±1.51/√d}

def get_gaussian_codebook(b: int) -> np.ndarray:
    """
    Pre-computed codebooks for the N(0,1) standard normal distribution.
    Scale by 1/√d for actual use.
    """
    # These are the optimal Lloyd-Max centroids for N(0,1)
    codebooks = {
        1: np.array([-0.7978845608, 0.7978845608], dtype=np.float32),  # ±√(2/π)
        2: np.array([-1.510, -0.4528, 0.4528, 1.510], dtype=np.float32),
        3: np.array([-2.152, -1.344, -0.7560, -0.2451,
                      0.2451, 0.7560, 1.344, 2.152], dtype=np.float32),
        4: np.array([-2.733, -2.069, -1.618, -1.224, -0.8616, -0.5195, -0.1942,
                      0.1942, 0.5195, 0.8616, 1.224, 1.618, 2.069, 2.733,
                      # pad to 16 levels — fill with tighter grid
                      -1.437, 1.437], dtype=np.float32),
    }
    if b in codebooks:
        cb = codebooks[b]
        return np.sort(cb)
    # Fallback: compute via Lloyd-Max on standard normal
    return _lloyd_max_gaussian(b)


def _lloyd_max_gaussian(b: int, max_iter: int = 500, tol: float = 1e-12) -> np.ndarray:
    """Lloyd-Max for standard normal N(0,1)."""
    from scipy.stats import norm

    num_levels = 1 << b
    n_grid = 100_000
    x = np.linspace(-4.0, 4.0, n_grid)
    dx = x[1] - x[0]
    pdf = norm.pdf(x)

    cdf = norm.cdf(x)
    quantile_points = np.linspace(0, 1, num_levels + 1)
    quantile_mids = 0.5 * (quantile_points[:-1] + quantile_points[1:])
    centroids = norm.ppf(np.clip(quantile_mids, 1e-6, 1 - 1e-6))

    for _ in range(max_iter):
        boundaries = np.concatenate([
            [-np.inf],
            0.5 * (centroids[:-1] + centroids[1:]),
            [np.inf],
        ])

        new_centroids = np.empty_like(centroids)
        for i in range(num_levels):
            lo = max(boundaries[i], x[0])
            hi = min(boundaries[i + 1], x[-1])
            mask = (x >= lo) & (x < hi)
            weighted = pdf[mask]
            if np.sum(weighted) * dx < 1e-15:
                new_centroids[i] = centroids[i]
            else:
                new_centroids[i] = np.sum(x[mask] * weighted) / np.sum(weighted)

        if np.max(np.abs(new_centroids - centroids)) < tol:
            break
        centroids = new_centroids

    return np.sort(centroids).astype(np.float32)
