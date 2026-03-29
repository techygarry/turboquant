"""
Rotation strategies for TurboQuant.

Two backends:
  1. QR rotation  — full d×d orthogonal matrix via QR decomposition of Gaussian.
     O(d²) storage, O(nd²) multiply. Exact uniform random rotation.

  2. Fast structured rotation — cascaded (Diagonal · Hadamard) blocks.
     O(d) storage, O(nd log d) multiply. Approximately uniform rotation via
     3 rounds of (random sign flip + Walsh-Hadamard transform).

     The key insight (Ailon & Chazelle 2009): applying HD three times gives
     a distribution very close to a Haar-random rotation, which is sufficient
     for TurboQuant's coordinate-independence argument to hold.

     For non-power-of-2 dimensions, we pad to the next power of 2 and truncate.
"""

import math
import numpy as np
from typing import Optional


# ─────────────────── Fast Walsh-Hadamard Transform ───────────────────

def _next_power_of_2(n: int) -> int:
    if n <= 0:
        return 1
    return 1 << (n - 1).bit_length()


def _fwht_inplace(x: np.ndarray) -> None:
    """
    In-place Fast Walsh-Hadamard Transform along the last axis.
    x must have last dimension = power of 2.
    Operates on 2D array (n, d).
    """
    d = x.shape[-1]
    h = 1
    while h < d:
        for i in range(0, d, h * 2):
            for j in range(i, i + h):
                a = x[..., j].copy()
                b = x[..., j + h].copy()
                x[..., j] = a + b
                x[..., j + h] = a - b
        h *= 2


def fwht(x: np.ndarray) -> np.ndarray:
    """
    Fast Walsh-Hadamard Transform (normalized) along last axis.
    Input shape: (..., d) where d is power of 2.
    Returns transformed array of same shape, normalized by 1/√d.
    """
    out = x.copy().astype(np.float32)
    _fwht_inplace(out)
    d = x.shape[-1]
    out /= math.sqrt(d)
    return out


def fwht_batch_vectorized(x: np.ndarray) -> np.ndarray:
    """
    Vectorized Fast Walsh-Hadamard Transform along last axis.
    Much faster than the loop version for large batches.
    """
    out = x.copy().astype(np.float32)
    d = out.shape[-1]
    h = 1
    while h < d:
        # Reshape to group pairs
        out_view = out.reshape(*out.shape[:-1], -1, 2 * h)
        left = out_view[..., :h].copy()
        right = out_view[..., h:].copy()
        out_view[..., :h] = left + right
        out_view[..., h:] = left - right
        h *= 2
    out /= math.sqrt(d)
    return out


# ─────────────────── Rotation Backends ───────────────────

class QRRotation:
    """Full QR rotation matrix. Exact Haar-random orthogonal transform."""

    def __init__(self, dim: int, seed: int = 42):
        self.dim = dim
        self.seed = seed
        self._matrix: Optional[np.ndarray] = None

    @property
    def matrix(self) -> np.ndarray:
        if self._matrix is None:
            rng = np.random.RandomState(self.seed)
            H = rng.randn(self.dim, self.dim).astype(np.float32)
            Q, R = np.linalg.qr(H)
            # Fix sign to ensure proper rotation
            diag_sign = np.sign(np.diag(R))
            diag_sign[diag_sign == 0] = 1
            Q = Q * diag_sign[np.newaxis, :]
            self._matrix = Q
        return self._matrix

    def rotate(self, x: np.ndarray) -> np.ndarray:
        """Apply rotation: y = Π · x.  x shape: (n, d) or (d,)."""
        return x @ self.matrix.T

    def inverse_rotate(self, y: np.ndarray) -> np.ndarray:
        """Apply inverse rotation: x = Πᵀ · y."""
        return y @ self.matrix

    def memory_bytes(self) -> int:
        return self.dim * self.dim * 4  # float32


class HadamardRotation:
    """
    Fast structured rotation using cascaded (D · H) blocks.

    Applies 3 rounds of: random diagonal sign flip → Walsh-Hadamard transform.
    This produces a near-Haar-random rotation with O(d log d) compute
    and O(d) storage (just 3 sign vectors).

    For non-power-of-2 dimensions, pads to next power of 2 and truncates.
    """

    NUM_ROUNDS = 3  # 3 rounds of D·H gives near-uniform rotation

    def __init__(self, dim: int, seed: int = 42):
        assert _is_power_of_2(dim), f"HadamardRotation requires power-of-2 dim, got {dim}"
        self.dim = dim
        self.seed = seed

        # Generate random sign vectors for each round
        rng = np.random.RandomState(seed)
        self.signs = []
        for _ in range(self.NUM_ROUNDS):
            s = rng.choice([-1.0, 1.0], size=dim).astype(np.float32)
            self.signs.append(s)

    def rotate(self, x: np.ndarray) -> np.ndarray:
        """Apply structured rotation. x shape: (n, d) or (d,)."""
        single = x.ndim == 1
        if single:
            x = x[np.newaxis, :]

        n, d = x.shape
        assert d == self.dim
        y = x.astype(np.float32).copy()

        # Apply 3 rounds of (sign flip + Hadamard)
        for signs in self.signs:
            y = y * signs[np.newaxis, :]       # D · y
            y = fwht_batch_vectorized(y)        # H · D · y

        if single:
            y = y[0]
        return y

    def inverse_rotate(self, y: np.ndarray) -> np.ndarray:
        """Apply inverse structured rotation (reverse order of operations)."""
        single = y.ndim == 1
        if single:
            y = y[np.newaxis, :]

        n, d = y.shape
        assert d == self.dim
        x = y.astype(np.float32).copy()

        # Apply rounds in reverse: H is self-inverse, D is self-inverse
        for signs in reversed(self.signs):
            x = fwht_batch_vectorized(x)        # H⁻¹ = H (Hadamard is self-inverse)
            x = x * signs[np.newaxis, :]         # D⁻¹ = D (diagonal signs are self-inverse)

        if single:
            x = x[0]
        return x

    def memory_bytes(self) -> int:
        return self.NUM_ROUNDS * self.dim * 4  # 3 sign vectors, float32


# ─────────────────── Factory ───────────────────

# Threshold: use Hadamard for dims >= this (QR rotation matrix would be >= 1MB)
HADAMARD_THRESHOLD = 512


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def create_rotation(dim: int, seed: int = 42, strategy: str = "auto"):
    """
    Create a rotation backend.

    Args:
        dim:      vector dimension
        seed:     random seed
        strategy: "auto" (pick based on dim), "qr", or "hadamard"

    Returns:
        QRRotation or HadamardRotation instance

    Note:
        Hadamard rotation requires power-of-2 dimensions for exact
        invertibility. Non-power-of-2 dims always use QR in auto mode.
    """
    if strategy == "qr":
        return QRRotation(dim, seed)
    elif strategy == "hadamard":
        if not _is_power_of_2(dim):
            raise ValueError(
                f"HadamardRotation requires power-of-2 dim, got {dim}. "
                f"Use strategy='auto' to fall back to QR for non-power-of-2."
            )
        return HadamardRotation(dim, seed)
    else:  # auto
        if dim >= HADAMARD_THRESHOLD and _is_power_of_2(dim):
            return HadamardRotation(dim, seed)
        else:
            return QRRotation(dim, seed)
