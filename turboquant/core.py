"""
Core TurboQuant algorithms — Algorithms 1 & 2 from arXiv 2504.19874
with block quantization for efficient handling of arbitrary dimensions.

Block quantization:
  For non-power-of-2 dimensions, vectors are split into blocks of
  block_size (default 256), each block normalized, rotated, and quantized
  independently. This allows O(d log block_size) rotation with O(block_size)
  memory regardless of the full vector dimension.
"""

import math
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from turboquant.codebook import get_codebook, quantize_scalar, dequantize_scalar
from turboquant.rotation import create_rotation, HadamardRotation, QRRotation, _is_power_of_2


DEFAULT_BLOCK_SIZE = 256


# ──────────────────────── Data containers ────────────────────────

@dataclass
class QuantizedMSE:
    indices: np.ndarray
    rotation_seed: int
    rotation_strategy: str
    codebook: np.ndarray
    norms: np.ndarray         # (n,) full vector norms
    dim: int
    bit_width: int
    block_size: int = 0
    block_norms: Optional[np.ndarray] = None  # (n, n_blocks) per-block norms

    def nbytes(self) -> int:
        bits_per_idx = self.bit_width
        n_indices = self.indices.size
        bn = self.block_norms.nbytes if self.block_norms is not None else 0
        return (n_indices * bits_per_idx + 7) // 8 + self.codebook.nbytes + self.norms.nbytes + bn


@dataclass
class QuantizedProd:
    mse_indices: np.ndarray
    qjl_signs: np.ndarray
    residual_norms: np.ndarray
    rotation_seed: int
    rotation_strategy: str
    projection_seed: int
    codebook: np.ndarray
    norms: np.ndarray
    dim: int
    bit_width: int
    block_size: int = 0
    block_norms: Optional[np.ndarray] = None

    def nbytes(self) -> int:
        mse_bits = (self.bit_width - 1) * self.mse_indices.size
        qjl_bits = self.qjl_signs.size * 8
        bn = self.block_norms.nbytes if self.block_norms is not None else 0
        return (mse_bits + qjl_bits + 7) // 8 + self.codebook.nbytes + self.norms.nbytes + self.residual_norms.nbytes + bn


# ──────────────────────── Block helpers ────────────────────────

def _choose_block_size(dim: int) -> int:
    """Returns 0 if dim is power-of-2 (no blocking needed), else a good block size."""
    if _is_power_of_2(dim):
        return 0
    for bs in [DEFAULT_BLOCK_SIZE, 128, 64, 32]:
        if dim % bs == 0:
            return bs
    return 64


def _get_rotation(block_size: int, block_idx: int, seed: int):
    """Get a Hadamard rotation for a specific block."""
    return create_rotation(block_size, seed + block_idx, "hadamard")


def _block_rotate_and_quantize(x_unit: np.ndarray, block_size: int, seed: int,
                                codebook: np.ndarray):
    """
    Block-wise: normalize each block → rotate → quantize.
    Returns indices (n, d) and block_norms (n, n_blocks).
    """
    n, d = x_unit.shape
    n_blocks = d // block_size
    all_indices = np.empty((n, d), dtype=np.int32)
    block_norms = np.empty((n, n_blocks), dtype=np.float32)

    for b in range(n_blocks):
        s, e = b * block_size, (b + 1) * block_size
        block = x_unit[:, s:e].copy()

        # Normalize each block
        bnorm = np.linalg.norm(block, axis=1).astype(np.float32)
        safe_bnorm = np.where(bnorm > 0, bnorm, 1.0)
        block_unit = block / safe_bnorm[:, np.newaxis]
        block_norms[:, b] = bnorm

        # Rotate
        rot = _get_rotation(block_size, b, seed)
        rotated = rot.rotate(block_unit)

        # Quantize
        all_indices[:, s:e] = quantize_scalar(rotated, codebook)

    return all_indices, block_norms


def _block_dequantize(indices: np.ndarray, block_norms: np.ndarray,
                       block_size: int, seed: int, codebook: np.ndarray):
    """Block-wise dequantize: look up centroids → inverse rotate → rescale by block norm."""
    n, d = indices.shape
    n_blocks = d // block_size
    result = np.empty((n, d), dtype=np.float32)

    for b in range(n_blocks):
        s, e = b * block_size, (b + 1) * block_size
        y_tilde = dequantize_scalar(indices[:, s:e], codebook)

        rot = _get_rotation(block_size, b, seed)
        block_hat = rot.inverse_rotate(y_tilde)

        block_hat *= block_norms[:, b:b+1]
        result[:, s:e] = block_hat

    return result


def _block_project(x: np.ndarray, block_size: int, seed: int, transpose: bool = False):
    """Block-diagonal random projection for QJL."""
    n, d = x.shape
    n_blocks = d // block_size
    result = np.zeros_like(x)

    for b in range(n_blocks):
        s, e = b * block_size, (b + 1) * block_size
        rng = np.random.RandomState(seed + b * 1000)
        S = rng.randn(block_size, block_size).astype(np.float32)
        if transpose:
            result[:, s:e] = x[:, s:e] @ S
        else:
            result[:, s:e] = x[:, s:e] @ S.T

    return result


def _generate_projection(d: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.randn(d, d).astype(np.float32)


# ──────────────────────── TurboQuant MSE ────────────────────────

class TurboQuantMSE:
    """
    Algorithm 1: TurboQuant optimized for MSE.
    Auto-selects block quantization for non-power-of-2 dims.
    """

    def __init__(self, dim: int, bit_width: int = 2, seed: int = 42,
                 rotation_strategy: str = "auto"):
        assert bit_width >= 1
        self.dim = dim
        self.bit_width = bit_width
        self.seed = seed
        self.rotation_strategy = rotation_strategy

        self.block_size = _choose_block_size(dim)
        effective_dim = self.block_size if self.block_size > 0 else dim
        self.codebook = get_codebook(effective_dim, bit_width)
        self._rotation_obj = None

    @property
    def _rotation(self):
        if self._rotation_obj is None:
            self._rotation_obj = create_rotation(self.dim, self.seed, self.rotation_strategy)
            if isinstance(self._rotation_obj, HadamardRotation):
                self.rotation_strategy = "hadamard"
            else:
                self.rotation_strategy = "qr"
        return self._rotation_obj

    def quantize(self, x: np.ndarray) -> QuantizedMSE:
        single = x.ndim == 1
        if single:
            x = x[np.newaxis, :]

        n, d = x.shape
        assert d == self.dim, f"Expected dim {self.dim}, got {d}"

        # Store full-vector norms and normalize
        norms = np.linalg.norm(x, axis=1).astype(np.float32)
        safe_norms = np.where(norms > 0, norms, 1.0)
        x_unit = x / safe_norms[:, np.newaxis]

        if self.block_size > 0:
            # Block quantization
            indices, block_norms = _block_rotate_and_quantize(
                x_unit, self.block_size, self.seed, self.codebook
            )
            rot_strat = "block_hadamard"
        else:
            # Full-dim rotation
            y = self._rotation.rotate(x_unit)
            indices = quantize_scalar(y, self.codebook)
            block_norms = None
            rot_strat = self.rotation_strategy

        if single:
            indices = indices[0]
            norms = norms[:1]
            if block_norms is not None:
                block_norms = block_norms[:1]

        return QuantizedMSE(
            indices=indices, rotation_seed=self.seed,
            rotation_strategy=rot_strat, codebook=self.codebook.copy(),
            norms=norms, dim=d, bit_width=self.bit_width,
            block_size=self.block_size, block_norms=block_norms,
        )

    def dequantize(self, q: QuantizedMSE) -> np.ndarray:
        indices = q.indices
        single = indices.ndim == 1
        if single:
            indices = indices[np.newaxis, :]

        if q.block_size > 0 and q.block_norms is not None:
            bn = q.block_norms
            if bn.ndim == 1:
                bn = bn[np.newaxis, :]
            x_tilde = _block_dequantize(
                indices, bn, q.block_size, q.rotation_seed, q.codebook
            )
        else:
            y_tilde = dequantize_scalar(indices, q.codebook)
            x_tilde = self._rotation.inverse_rotate(y_tilde)

        x_tilde = x_tilde * q.norms[:, np.newaxis]

        if single:
            x_tilde = x_tilde[0]
        return x_tilde

    def distortion_mse(self, x: np.ndarray, x_hat: np.ndarray) -> float:
        if x.ndim == 1:
            return float(np.mean((x - x_hat) ** 2))
        return float(np.mean(np.sum((x - x_hat) ** 2, axis=1)))


# ──────────────────────── TurboQuant Prod ────────────────────────

class TurboQuantProd:
    """Algorithm 2: TurboQuant optimized for unbiased inner product."""

    def __init__(self, dim: int, bit_width: int = 3, seed: int = 42,
                 proj_seed: int = 137, rotation_strategy: str = "auto"):
        assert bit_width >= 2
        self.dim = dim
        self.bit_width = bit_width
        self.seed = seed
        self.proj_seed = proj_seed
        self.rotation_strategy = rotation_strategy
        self.mse_quantizer = TurboQuantMSE(dim, bit_width - 1, seed, rotation_strategy)
        self.block_size = self.mse_quantizer.block_size
        self._projection = None

    @property
    def projection(self) -> np.ndarray:
        if self._projection is None:
            self._projection = _generate_projection(self.dim, self.proj_seed)
        return self._projection

    def _project(self, x: np.ndarray) -> np.ndarray:
        if self.block_size > 0:
            return _block_project(x, self.block_size, self.proj_seed, transpose=False)
        return x @ self.projection.T

    def _project_transpose(self, x: np.ndarray) -> np.ndarray:
        if self.block_size > 0:
            return _block_project(x, self.block_size, self.proj_seed, transpose=True)
        return x @ self.projection

    def quantize(self, x: np.ndarray) -> QuantizedProd:
        single = x.ndim == 1
        if single:
            x = x[np.newaxis, :]

        n, d = x.shape
        assert d == self.dim

        norms = np.linalg.norm(x, axis=1).astype(np.float32)
        safe_norms = np.where(norms > 0, norms, 1.0)
        x_unit = x / safe_norms[:, np.newaxis]

        q_mse = self.mse_quantizer.quantize(x_unit)
        x_mse = self.mse_quantizer.dequantize(q_mse)

        r = x_unit - x_mse
        residual_norms = np.linalg.norm(r, axis=1).astype(np.float32)

        sr = self._project(r)
        qjl_signs = (sr >= 0).astype(np.uint8)
        qjl_packed = np.packbits(qjl_signs, axis=-1)

        rot_strategy = q_mse.rotation_strategy

        if single:
            q_mse.indices = q_mse.indices[0]

        return QuantizedProd(
            mse_indices=q_mse.indices, qjl_signs=qjl_packed,
            residual_norms=residual_norms,
            rotation_seed=self.seed, rotation_strategy=rot_strategy,
            projection_seed=self.proj_seed, codebook=q_mse.codebook.copy(),
            norms=norms, dim=d, bit_width=self.bit_width,
            block_size=self.block_size, block_norms=q_mse.block_norms,
        )

    def dequantize(self, q: QuantizedProd) -> np.ndarray:
        indices = q.mse_indices
        single = indices.ndim == 1
        if single:
            indices = indices[np.newaxis, :]

        n = indices.shape[0]
        d = q.dim

        if q.block_size > 0 and q.block_norms is not None:
            bn = q.block_norms
            if bn.ndim == 1:
                bn = bn[np.newaxis, :]
            x_mse = _block_dequantize(indices, bn, q.block_size, q.rotation_seed, q.codebook)
        else:
            y_tilde = dequantize_scalar(indices, q.codebook)
            x_mse = self.mse_quantizer._rotation.inverse_rotate(y_tilde)

        qjl_unpacked = np.unpackbits(q.qjl_signs, axis=-1)[:, :d]
        qjl_signed = qjl_unpacked.astype(np.float32) * 2.0 - 1.0

        scale = math.sqrt(math.pi / 2) / d
        gamma = q.residual_norms
        x_qjl = scale * self._project_transpose(qjl_signed) * gamma[:, np.newaxis]

        x_hat = (x_mse + x_qjl) * q.norms[:, np.newaxis]

        if single:
            x_hat = x_hat[0]
        return x_hat

    def inner_product(self, q: QuantizedProd, y: np.ndarray) -> np.ndarray:
        x_hat = self.dequantize(q)
        if y.ndim == 1:
            return x_hat @ y
        return x_hat @ y.T


# ──────────────────────── Torch wrappers ────────────────────────

def quantize_tensor(tensor: torch.Tensor, bit_width: int = 2,
                    mode: str = "mse", seed: int = 42,
                    rotation_strategy: str = "auto") -> dict:
    original_shape = tensor.shape
    device = tensor.device
    x = tensor.detach().cpu().float().numpy()
    if x.ndim == 1:
        x = x[np.newaxis, :]
    elif x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])

    if mode == "mse":
        quantizer = TurboQuantMSE(x.shape[1], bit_width, seed, rotation_strategy)
        q = quantizer.quantize(x)
    else:
        quantizer = TurboQuantProd(x.shape[1], bit_width, seed, rotation_strategy=rotation_strategy)
        q = quantizer.quantize(x)
    return {"type": mode, "data": q, "original_shape": original_shape, "device": str(device)}


def dequantize_tensor(qdata: dict) -> torch.Tensor:
    mode = qdata["type"]
    q = qdata["data"]
    shape = qdata["original_shape"]
    device = qdata.get("device", "cpu")
    rot_strategy = q.rotation_strategy

    if mode == "mse":
        quantizer = TurboQuantMSE(q.dim, q.bit_width, q.rotation_seed, rot_strategy)
        quantizer.block_size = q.block_size
        x_hat = quantizer.dequantize(q)
    else:
        quantizer = TurboQuantProd(q.dim, q.bit_width, q.rotation_seed, rotation_strategy=rot_strategy)
        quantizer.block_size = q.block_size
        x_hat = quantizer.dequantize(q)

    tensor = torch.from_numpy(x_hat).float().reshape(shape)
    if device != "cpu":
        tensor = tensor.to(device)
    return tensor
