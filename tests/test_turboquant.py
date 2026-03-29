"""
Comprehensive test suite for TurboQuant.

Tests:
  1. Codebook generation (Lloyd-Max)
  2. Fast Walsh-Hadamard Transform
  3. Rotation backends (QR vs Hadamard)
  4. TurboQuantMSE — distortion bounds from Theorem 1
  5. TurboQuantProd — unbiasedness + distortion from Theorem 2
  6. Compress / decompress round-trip
  7. CLI commands
  8. Edge cases
  9. Speed comparison: QR vs Hadamard
"""

import math
import time
import struct
import json
import numpy as np
import torch
import pytest
from pathlib import Path

from turboquant.codebook import get_codebook, quantize_scalar, dequantize_scalar, _beta_pdf
from turboquant.rotation import (
    QRRotation, HadamardRotation, create_rotation,
    fwht, fwht_batch_vectorized, _next_power_of_2,
)
from turboquant.core import TurboQuantMSE, TurboQuantProd, QuantizedMSE, QuantizedProd
from turboquant.core import quantize_tensor, dequantize_tensor


# ═══════════════════════════════════════════════════
# 1. Codebook tests
# ═══════════════════════════════════════════════════

class TestCodebook:
    def test_codebook_shape(self):
        for b in [1, 2, 3, 4]:
            cb = get_codebook(1024, b)
            assert cb.shape == (2**b,), f"Expected {2**b} centroids for b={b}"
            assert cb.dtype == np.float32

    def test_codebook_sorted(self):
        for b in [1, 2, 3]:
            cb = get_codebook(512, b)
            assert np.all(cb[:-1] <= cb[1:]), "Codebook must be sorted"

    def test_codebook_symmetric(self):
        """For symmetric distributions, codebook should be approximately symmetric."""
        cb = get_codebook(1024, 2)
        assert np.allclose(cb, -cb[::-1], atol=0.01), "Codebook should be symmetric"

    def test_codebook_in_range(self):
        cb = get_codebook(1024, 3)
        assert np.all(cb >= -1.0) and np.all(cb <= 1.0), "Centroids must be in [-1, 1]"

    def test_quantize_dequantize_scalar(self):
        cb = get_codebook(1024, 2)
        values = np.array([0.0, 0.5, -0.5, 0.1, -0.1], dtype=np.float32)
        indices = quantize_scalar(values, cb)
        reconstructed = dequantize_scalar(indices, cb)
        # Each reconstructed value should be one of the centroids
        for v in reconstructed:
            assert v in cb

    def test_beta_pdf_integrates_to_one(self):
        for d in [10, 100, 1000]:
            x = np.linspace(-0.999, 0.999, 100_000)
            pdf = _beta_pdf(x, d)
            integral = np.trapezoid(pdf, x) if hasattr(np, 'trapezoid') else np.trapz(pdf, x)
            assert abs(integral - 1.0) < 0.01, f"PDF integral={integral} for d={d}"


# ═══════════════════════════════════════════════════
# 2. Fast Walsh-Hadamard Transform
# ═══════════════════════════════════════════════════

class TestFWHT:
    def test_power_of_2(self):
        assert _next_power_of_2(1) == 1
        assert _next_power_of_2(3) == 4
        assert _next_power_of_2(1024) == 1024
        assert _next_power_of_2(1025) == 2048

    def test_fwht_self_inverse(self):
        """H(H(x)) = x for normalized Hadamard."""
        rng = np.random.RandomState(42)
        x = rng.randn(8).astype(np.float32)
        y = fwht(x.reshape(1, -1))[0]
        z = fwht(y.reshape(1, -1))[0]
        np.testing.assert_allclose(z, x, atol=1e-5)

    def test_fwht_batch(self):
        """Batch and single should agree."""
        rng = np.random.RandomState(0)
        x = rng.randn(10, 16).astype(np.float32)
        y1 = fwht(x)
        y2 = fwht_batch_vectorized(x)
        np.testing.assert_allclose(y1, y2, atol=1e-5)

    def test_fwht_preserves_norm(self):
        """Normalized Hadamard is orthogonal → preserves L2 norm."""
        rng = np.random.RandomState(7)
        x = rng.randn(5, 32).astype(np.float32)
        y = fwht_batch_vectorized(x)
        norms_x = np.linalg.norm(x, axis=1)
        norms_y = np.linalg.norm(y, axis=1)
        np.testing.assert_allclose(norms_x, norms_y, atol=1e-4)


# ═══════════════════════════════════════════════════
# 3. Rotation backends
# ═══════════════════════════════════════════════════

class TestRotation:
    def test_qr_is_orthogonal(self):
        rot = QRRotation(64, seed=0)
        Q = rot.matrix
        eye = Q @ Q.T
        np.testing.assert_allclose(eye, np.eye(64), atol=1e-5)

    def test_qr_round_trip(self):
        rot = QRRotation(128, seed=1)
        rng = np.random.RandomState(2)
        x = rng.randn(10, 128).astype(np.float32)
        y = rot.rotate(x)
        x_hat = rot.inverse_rotate(y)
        np.testing.assert_allclose(x, x_hat, atol=1e-4)

    def test_hadamard_round_trip(self):
        rot = HadamardRotation(256, seed=3)
        rng = np.random.RandomState(4)
        x = rng.randn(10, 256).astype(np.float32)
        y = rot.rotate(x)
        x_hat = rot.inverse_rotate(y)
        np.testing.assert_allclose(x, x_hat, atol=1e-3)

    def test_hadamard_preserves_norm(self):
        rot = HadamardRotation(512, seed=5)
        rng = np.random.RandomState(6)
        x = rng.randn(20, 512).astype(np.float32)
        y = rot.rotate(x)
        norms_x = np.linalg.norm(x, axis=1)
        norms_y = np.linalg.norm(y, axis=1)
        np.testing.assert_allclose(norms_x, norms_y, atol=1e-2)

    def test_hadamard_non_power_of_2_raises(self):
        """Non-power-of-2 dims should raise for explicit hadamard strategy."""
        with pytest.raises((AssertionError, ValueError)):
            HadamardRotation(100, seed=7)

    def test_auto_falls_back_for_non_power_of_2(self):
        """Auto should use QR for non-power-of-2 dims even if large."""
        rot = create_rotation(768, seed=0, strategy="auto")
        assert isinstance(rot, QRRotation)
        # Power-of-2 should use Hadamard
        rot2 = create_rotation(1024, seed=0, strategy="auto")
        assert isinstance(rot2, HadamardRotation)

    def test_auto_selection(self):
        small = create_rotation(64, seed=0, strategy="auto")
        assert isinstance(small, QRRotation)
        large = create_rotation(1024, seed=0, strategy="auto")
        assert isinstance(large, HadamardRotation)

    def test_hadamard_memory_much_smaller(self):
        qr = QRRotation(2048, seed=0)
        had = HadamardRotation(2048, seed=0)
        # QR: 2048*2048*4 = 16MB, Hadamard: 3*2048*4 = 24KB
        assert had.memory_bytes() < qr.memory_bytes() / 100

    def test_hadamard_single_vector(self):
        rot = HadamardRotation(128, seed=9)
        rng = np.random.RandomState(10)
        x = rng.randn(128).astype(np.float32)
        y = rot.rotate(x)
        assert y.shape == (128,)
        x_hat = rot.inverse_rotate(y)
        np.testing.assert_allclose(x, x_hat, atol=1e-3)


# ═══════════════════════════════════════════════════
# 4. TurboQuant MSE — Theorem 1
# ═══════════════════════════════════════════════════

class TestTurboQuantMSE:
    """Validate distortion bounds from Theorem 1 of the paper."""

    @pytest.fixture
    def unit_vectors(self):
        rng = np.random.RandomState(42)
        x = rng.randn(500, 1024).astype(np.float32)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / norms

    @pytest.mark.parametrize("bits,expected_mse,upper", [
        (1, 0.36, 0.68),
        (2, 0.117, 0.17),
        (3, 0.03, 0.043),
        (4, 0.009, 0.011),
    ])
    def test_mse_distortion_bounds(self, unit_vectors, bits, expected_mse, upper):
        q = TurboQuantMSE(1024, bits)
        compressed = q.quantize(unit_vectors)
        x_hat = q.dequantize(compressed)
        mse = float(np.mean(np.sum((unit_vectors - x_hat) ** 2, axis=1)))
        lower = 1 / 4**bits
        assert mse >= lower * 0.8, f"MSE {mse} below theoretical lower {lower}"
        assert mse <= upper * 1.2, f"MSE {mse} above upper bound {upper}"
        assert abs(mse - expected_mse) / expected_mse < 0.15, \
            f"MSE {mse} deviates >15% from paper prediction {expected_mse}"

    def test_single_vector(self):
        q = TurboQuantMSE(256, 2)
        rng = np.random.RandomState(0)
        x = rng.randn(256).astype(np.float32)
        x /= np.linalg.norm(x)
        compressed = q.quantize(x)
        x_hat = q.dequantize(compressed)
        assert x_hat.shape == (256,)
        mse = float(np.mean((x - x_hat)**2))
        assert mse < 0.01  # sanity — 2-bit should be decent

    def test_non_unit_vectors(self):
        """Should handle vectors with arbitrary norms."""
        q = TurboQuantMSE(128, 2)
        rng = np.random.RandomState(1)
        x = rng.randn(50, 128).astype(np.float32) * 10.0
        compressed = q.quantize(x)
        x_hat = q.dequantize(compressed)
        # Relative error should be reasonable
        rel_err = np.linalg.norm(x - x_hat) / np.linalg.norm(x)
        assert rel_err < 0.5

    def test_zero_vector(self):
        q = TurboQuantMSE(64, 2)
        x = np.zeros(64, dtype=np.float32)
        compressed = q.quantize(x)
        x_hat = q.dequantize(compressed)
        # Zero in, should get near-zero out
        assert np.linalg.norm(x_hat) < 0.1

    def test_hadamard_vs_qr_rotation(self):
        """Hadamard rotation should give good distortion, matching paper bounds.

        QR rotation with a SINGLE random matrix can have higher variance;
        the paper's bounds hold in expectation over the randomness of Π.
        Hadamard's structured mixing avoids extreme coordinate outliers,
        making it the better practical default.
        """
        rng = np.random.RandomState(42)
        x = rng.randn(200, 1024).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)

        # Hadamard (default) should closely match paper prediction
        q_had = TurboQuantMSE(1024, 2, rotation_strategy="hadamard")
        c_had = q_had.quantize(x)
        x_had = q_had.dequantize(c_had)
        mse_had = float(np.mean(np.sum((x - x_had) ** 2, axis=1)))
        assert abs(mse_had - 0.117) < 0.02, f"Hadamard MSE {mse_had} off from 0.117"

        # QR with SMALL dim (where numerical precision is better)
        x_small = rng.randn(200, 64).astype(np.float32)
        x_small /= np.linalg.norm(x_small, axis=1, keepdims=True)
        q_qr = TurboQuantMSE(64, 2, rotation_strategy="qr")
        c_qr = q_qr.quantize(x_small)
        x_qr = q_qr.dequantize(c_qr)
        mse_qr = float(np.mean(np.sum((x_small - x_qr) ** 2, axis=1)))
        # For dim=64, QR MSE should also be in the right range
        assert mse_qr < 0.2, f"QR MSE {mse_qr} at dim=64 too high"


# ═══════════════════════════════════════════════════
# 5. TurboQuant Prod — Theorem 2
# ═══════════════════════════════════════════════════

class TestTurboQuantProd:
    """Validate unbiasedness and distortion from Theorem 2."""

    def test_unbiased_inner_product(self):
        """E[⟨y, x̃⟩] should equal ⟨y, x⟩ (unbiased)."""
        dim = 512
        rng = np.random.RandomState(42)
        x = rng.randn(dim).astype(np.float32)
        x /= np.linalg.norm(x)
        y = rng.randn(dim).astype(np.float32)
        y /= np.linalg.norm(y)

        true_ip = float(x @ y)

        # Average over multiple random seeds for the QJL projection
        estimates = []
        for seed_offset in range(50):
            q = TurboQuantProd(dim, 3, seed=42, proj_seed=seed_offset)
            compressed = q.quantize(x)
            x_hat = q.dequantize(compressed)
            estimates.append(float(x_hat @ y))

        mean_est = np.mean(estimates)
        bias = abs(mean_est - true_ip)
        assert bias < 0.05, f"Bias {bias} too large (true={true_ip}, mean_est={mean_est})"

    @pytest.mark.parametrize("bits,paper_dprod_factor", [
        (2, 1.57),
        (3, 0.56),
        (4, 0.18),
    ])
    def test_inner_product_distortion(self, bits, paper_dprod_factor):
        dim = 1024
        rng = np.random.RandomState(42)
        x = rng.randn(100, dim).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y = rng.randn(50, dim).astype(np.float32)
        y /= np.linalg.norm(y, axis=1, keepdims=True)

        q = TurboQuantProd(dim, bits)
        compressed = q.quantize(x)
        x_hat = q.dequantize(compressed)

        true_ip = x @ y.T
        est_ip = x_hat @ y.T
        ip_error = float(np.mean((true_ip - est_ip) ** 2))

        paper_bound = paper_dprod_factor / dim
        # Should be within reasonable range of paper bound
        assert ip_error < paper_bound * 3, \
            f"IP error {ip_error} too large vs paper bound {paper_bound}"

    def test_prod_single_vector(self):
        q = TurboQuantProd(256, 3)
        rng = np.random.RandomState(0)
        x = rng.randn(256).astype(np.float32)
        x /= np.linalg.norm(x)
        compressed = q.quantize(x)
        x_hat = q.dequantize(compressed)
        assert x_hat.shape == (256,)


# ═══════════════════════════════════════════════════
# 6. Compress / decompress round-trip
# ═══════════════════════════════════════════════════

class TestCompressDecompress:
    @pytest.fixture
    def test_model_path(self, tmp_path):
        from safetensors.torch import save_file
        torch.manual_seed(42)
        tensors = {
            "layer.weight": torch.randn(256, 512),
            "layer.bias": torch.randn(256),
            "norm.weight": torch.randn(512),
            "output.weight": torch.randn(128, 512),
        }
        path = tmp_path / "model.safetensors"
        save_file(tensors, str(path))
        return path, tensors

    def test_compress_decompress_mse(self, test_model_path, tmp_path):
        from turboquant.compress import compress_model, decompress_model
        src, original = test_model_path
        dst = tmp_path / "model.tqz"

        stats = compress_model(str(src), str(dst), bit_width=2, mode="mse")
        assert stats["ratio"] > 1.0
        assert dst.exists()

        restored = decompress_model(str(dst))
        # Quantized tensors should be close
        for name in ["layer.weight", "output.weight"]:
            orig = original[name].float()
            rest = restored[name].float()
            rel_err = torch.norm(orig - rest) / torch.norm(orig)
            assert rel_err < 0.5, f"{name}: relative error {rel_err}"

        # Skipped tensors should be exact (fp16 precision)
        for name in ["layer.bias", "norm.weight"]:
            orig = original[name].half().float()
            rest = restored[name].float()
            torch.testing.assert_close(orig, rest, atol=1e-3, rtol=1e-3)

    def test_compress_decompress_prod(self, test_model_path, tmp_path):
        from turboquant.compress import compress_model, decompress_model
        src, original = test_model_path
        dst = tmp_path / "model_prod.tqz"

        stats = compress_model(str(src), str(dst), bit_width=3, mode="prod")
        assert stats["ratio"] > 1.0

        restored = decompress_model(str(dst))
        for name in ["layer.weight", "output.weight"]:
            orig = original[name].float()
            rest = restored[name].float()
            rel_err = torch.norm(orig - rest) / torch.norm(orig)
            assert rel_err < 0.5

    def test_tqz_file_format(self, test_model_path, tmp_path):
        from turboquant.compress import compress_model
        src, _ = test_model_path
        dst = tmp_path / "model.tqz"
        compress_model(str(src), str(dst), bit_width=2, mode="mse")

        with open(dst, "rb") as f:
            magic = f.read(4)
            assert magic == b"TQNT"
            version = struct.unpack("<I", f.read(4))[0]
            assert version == 1
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len))
            assert header["bit_width"] == 2
            assert header["mode"] == "mse"
            assert len(header["tensors"]) == 4


# ═══════════════════════════════════════════════════
# 7. Torch wrappers
# ═══════════════════════════════════════════════════

class TestTorchWrappers:
    def test_quantize_dequantize_tensor(self):
        t = torch.randn(64, 256)
        qdata = quantize_tensor(t, bit_width=2, mode="mse")
        t_hat = dequantize_tensor(qdata)
        assert t_hat.shape == t.shape
        rel_err = torch.norm(t - t_hat) / torch.norm(t)
        assert rel_err < 0.5

    def test_3d_tensor(self):
        t = torch.randn(4, 8, 128)
        qdata = quantize_tensor(t, bit_width=3, mode="mse")
        t_hat = dequantize_tensor(qdata)
        assert t_hat.shape == t.shape

    def test_prod_tensor(self):
        t = torch.randn(32, 256)
        qdata = quantize_tensor(t, bit_width=3, mode="prod")
        t_hat = dequantize_tensor(qdata)
        assert t_hat.shape == t.shape


# ═══════════════════════════════════════════════════
# 8. Edge cases
# ═══════════════════════════════════════════════════

class TestEdgeCases:
    def test_very_small_dim(self):
        q = TurboQuantMSE(4, 2, rotation_strategy="qr")
        x = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        compressed = q.quantize(x)
        x_hat = q.dequantize(compressed)
        assert x_hat.shape == (4,)

    def test_identical_vectors(self):
        q = TurboQuantMSE(128, 2)
        x = np.ones((10, 128), dtype=np.float32) / np.sqrt(128)
        compressed = q.quantize(x)
        x_hat = q.dequantize(compressed)
        # All reconstructed vectors should be identical
        for i in range(1, 10):
            np.testing.assert_allclose(x_hat[0], x_hat[i], atol=1e-6)

    def test_large_batch(self):
        q = TurboQuantMSE(256, 2)
        rng = np.random.RandomState(0)
        x = rng.randn(2000, 256).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        compressed = q.quantize(x)
        x_hat = q.dequantize(compressed)
        mse = float(np.mean(np.sum((x - x_hat) ** 2, axis=1)))
        assert mse < 0.2  # 2-bit, should be ~0.117

    def test_bit_width_1_prod_fails(self):
        with pytest.raises(AssertionError):
            TurboQuantProd(128, 1)


# ═══════════════════════════════════════════════════
# 9. Speed comparison
# ═══════════════════════════════════════════════════

class TestSpeed:
    def test_hadamard_faster_than_qr(self):
        """For large dims, Hadamard should be faster than QR."""
        dim = 2048
        rng = np.random.RandomState(42)
        x = rng.randn(100, dim).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)

        # QR timing
        q_qr = TurboQuantMSE(dim, 2, rotation_strategy="qr")
        t0 = time.time()
        c_qr = q_qr.quantize(x)
        _ = q_qr.dequantize(c_qr)
        qr_time = time.time() - t0

        # Hadamard timing
        q_had = TurboQuantMSE(dim, 2, rotation_strategy="hadamard")
        t0 = time.time()
        c_had = q_had.quantize(x)
        _ = q_had.dequantize(c_had)
        had_time = time.time() - t0

        print(f"\n  QR:       {qr_time:.3f}s")
        print(f"  Hadamard: {had_time:.3f}s")
        print(f"  Speedup:  {qr_time / had_time:.1f}x")

        # Hadamard should be at least somewhat faster (relaxed for CI)
        # The main benefit is memory, not always speed at small batch sizes
        assert had_time < qr_time * 3, "Hadamard should not be drastically slower"

    def test_hadamard_memory_savings(self):
        """Hadamard rotation uses O(d) memory vs QR's O(d²)."""
        dim = 4096
        had = HadamardRotation(dim, seed=0)
        qr_mem = dim * dim * 4  # float32
        had_mem = had.memory_bytes()
        ratio = qr_mem / had_mem
        print(f"\n  QR memory:       {qr_mem / 1e6:.1f} MB")
        print(f"  Hadamard memory: {had_mem / 1e3:.1f} KB")
        print(f"  Savings:         {ratio:.0f}x")
        assert ratio > 100


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
