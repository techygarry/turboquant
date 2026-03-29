"""
Model compression utilities — compress/decompress full LLM weight files.

Supports:
  - safetensors format  (preferred)
  - PyTorch .bin / .pt   (fallback)
  - HuggingFace model ID (auto-download + compress)

Compression strategy:
  - Each weight tensor is treated as a matrix of row-vectors
  - Small tensors (< 64 elements) are kept in fp16 (overhead not worth it)
  - Bias vectors, layer norms, and embeddings can optionally be kept in fp16
"""

import os
import json
import struct
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from typing import Optional
from dataclasses import dataclass, asdict

from turboquant.core import TurboQuantMSE, TurboQuantProd


# ──────────── Compressed file format (.tqz) ────────────
#
#  Header (JSON):
#    - version, bit_width, mode, original_format
#    - tensor_metadata: {name: {shape, dtype, offset, nbytes, quantized, seed, ...}}
#
#  Body (binary):
#    - For quantized tensors: packed indices + codebook + norms
#    - For unquantized tensors: raw fp16 bytes

MAGIC = b"TQNT"
FORMAT_VERSION = 1
MIN_DIM_FOR_QUANT = 64  # Don't quantize tensors smaller than this


@dataclass
class TensorMeta:
    name: str
    shape: list
    dtype: str
    quantized: bool
    offset: int
    nbytes: int
    bit_width: int = 0
    mode: str = ""
    seed: int = 0
    codebook_offset: int = 0
    codebook_size: int = 0
    norms_offset: int = 0
    norms_size: int = 0
    rotation_strategy: str = "auto"
    block_size: int = 0
    block_norms_offset: int = 0
    block_norms_size: int = 0
    # For prod mode
    qjl_offset: int = 0
    qjl_size: int = 0
    residual_norms_offset: int = 0
    residual_norms_size: int = 0
    proj_seed: int = 0


def _should_quantize(name: str, shape: list, skip_patterns: list[str]) -> bool:
    """Decide whether a tensor should be quantized or kept in fp16."""
    # Too small
    if len(shape) < 2 or shape[-1] < MIN_DIM_FOR_QUANT:
        return False
    # Skip patterns (layer norm, bias, embeddings by default)
    for pattern in skip_patterns:
        if pattern in name:
            return False
    return True


def _pack_indices(indices: np.ndarray, bit_width: int) -> bytes:
    """Pack b-bit indices into a compact byte array."""
    if bit_width == 8:
        return indices.astype(np.uint8).tobytes()
    elif bit_width <= 4:
        # Pack using numpy bit operations
        flat = indices.ravel().astype(np.uint32)
        vals_per_byte = 8 // bit_width
        # Pad to multiple of vals_per_byte
        pad_len = (vals_per_byte - len(flat) % vals_per_byte) % vals_per_byte
        if pad_len:
            flat = np.concatenate([flat, np.zeros(pad_len, dtype=np.uint32)])
        # Pack
        packed = np.zeros(len(flat) // vals_per_byte, dtype=np.uint8)
        for i in range(vals_per_byte):
            packed |= (flat[i::vals_per_byte] & ((1 << bit_width) - 1)).astype(np.uint8) << (i * bit_width)
        return packed.tobytes()
    else:
        # For bit_width > 4 and < 8, use uint8
        return indices.astype(np.uint8).tobytes()


def _unpack_indices(data: bytes, bit_width: int, total_elements: int) -> np.ndarray:
    """Unpack b-bit indices from compact byte array."""
    if bit_width == 8:
        return np.frombuffer(data, dtype=np.uint8)[:total_elements].astype(np.int32)
    elif bit_width <= 4:
        packed = np.frombuffer(data, dtype=np.uint8)
        vals_per_byte = 8 // bit_width
        mask = (1 << bit_width) - 1
        result = np.zeros(len(packed) * vals_per_byte, dtype=np.int32)
        for i in range(vals_per_byte):
            result[i::vals_per_byte] = (packed >> (i * bit_width)) & mask
        return result[:total_elements]
    else:
        return np.frombuffer(data, dtype=np.uint8)[:total_elements].astype(np.int32)


def compress_model(
    input_path: str,
    output_path: str,
    bit_width: int = 2,
    mode: str = "mse",
    seed: int = 42,
    skip_patterns: Optional[list[str]] = None,
) -> dict:
    """
    Compress an LLM model file using TurboQuant.

    Args:
        input_path:    path to .safetensors, .bin, or .pt file
        output_path:   path for compressed .tqz output
        bit_width:     bits per coordinate (1-8)
        mode:          "mse" or "prod"
        seed:          random seed for reproducibility
        skip_patterns: tensor name patterns to skip (kept in fp16)

    Returns:
        dict with compression statistics
    """
    if skip_patterns is None:
        skip_patterns = ["layernorm", "layer_norm", "ln_", "bias", "embed"]

    input_path = Path(input_path)
    output_path = Path(output_path)

    # Load tensors
    tensors = _load_tensors(input_path)

    print(f"Loaded {len(tensors)} tensors from {input_path.name}")
    original_size = sum(t.numel() * t.element_size() for t in tensors.values())
    print(f"Original size: {original_size / 1e9:.2f} GB")

    metadata = {}
    body_parts = []
    current_offset = 0
    stats = {"quantized": 0, "skipped": 0, "original_bytes": original_size}

    for name, tensor in tqdm(tensors.items(), desc="Compressing"):
        shape = list(tensor.shape)

        if not _should_quantize(name, shape, skip_patterns):
            # Store as fp16
            fp16_bytes = tensor.half().cpu().numpy().tobytes()
            metadata[name] = TensorMeta(
                name=name, shape=shape, dtype="float16",
                quantized=False, offset=current_offset, nbytes=len(fp16_bytes),
            )
            body_parts.append(fp16_bytes)
            current_offset += len(fp16_bytes)
            stats["skipped"] += 1
            continue

        # Quantize
        x = tensor.detach().cpu().float().numpy()
        orig_shape = x.shape
        if x.ndim == 1:
            x = x[np.newaxis, :]
        elif x.ndim > 2:
            x = x.reshape(-1, x.shape[-1])

        n, d = x.shape

        if mode == "mse":
            quantizer = TurboQuantMSE(d, bit_width, seed)
            q = quantizer.quantize(x)

            idx_bytes = _pack_indices(q.indices.reshape(n, d), bit_width)
            cb_bytes = q.codebook.tobytes()
            norms_bytes = q.norms.tobytes()
            bn_bytes = q.block_norms.tobytes() if q.block_norms is not None else b""

            off = current_offset
            meta = TensorMeta(
                name=name, shape=shape, dtype=str(tensor.dtype),
                quantized=True, offset=off, nbytes=len(idx_bytes),
                bit_width=bit_width, mode="mse", seed=seed,
                rotation_strategy=q.rotation_strategy,
                block_size=q.block_size,
                codebook_offset=off + len(idx_bytes),
                codebook_size=len(cb_bytes),
                norms_offset=off + len(idx_bytes) + len(cb_bytes),
                norms_size=len(norms_bytes),
                block_norms_offset=off + len(idx_bytes) + len(cb_bytes) + len(norms_bytes),
                block_norms_size=len(bn_bytes),
            )

            total_bytes = idx_bytes + cb_bytes + norms_bytes + bn_bytes
            body_parts.append(total_bytes)
            metadata[name] = meta
            current_offset += len(total_bytes)

        else:  # prod
            quantizer = TurboQuantProd(d, bit_width, seed)
            q = quantizer.quantize(x)

            idx_bytes = _pack_indices(q.mse_indices.reshape(n, d), bit_width - 1)
            cb_bytes = q.codebook.tobytes()
            norms_bytes = q.norms.tobytes()
            bn_bytes = q.block_norms.tobytes() if q.block_norms is not None else b""
            qjl_bytes = q.qjl_signs.tobytes()
            rnorms_bytes = q.residual_norms.tobytes()

            off = current_offset
            base = off + len(idx_bytes) + len(cb_bytes) + len(norms_bytes) + len(bn_bytes)
            meta = TensorMeta(
                name=name, shape=shape, dtype=str(tensor.dtype),
                quantized=True, offset=off, nbytes=len(idx_bytes),
                bit_width=bit_width, mode="prod", seed=seed,
                rotation_strategy=q.rotation_strategy,
                block_size=q.block_size,
                codebook_offset=off + len(idx_bytes),
                codebook_size=len(cb_bytes),
                norms_offset=off + len(idx_bytes) + len(cb_bytes),
                norms_size=len(norms_bytes),
                block_norms_offset=off + len(idx_bytes) + len(cb_bytes) + len(norms_bytes),
                block_norms_size=len(bn_bytes),
                qjl_offset=base,
                qjl_size=len(qjl_bytes),
                residual_norms_offset=base + len(qjl_bytes),
                residual_norms_size=len(rnorms_bytes),
                proj_seed=137,
            )

            total_bytes = idx_bytes + cb_bytes + norms_bytes + bn_bytes + qjl_bytes + rnorms_bytes
            body_parts.append(total_bytes)
            metadata[name] = meta
            current_offset += len(total_bytes)

        stats["quantized"] += 1

    # Write .tqz file
    header = {
        "magic": MAGIC.decode(),
        "version": FORMAT_VERSION,
        "bit_width": bit_width,
        "mode": mode,
        "seed": seed,
        "tensors": {k: asdict(v) for k, v in metadata.items()},
    }
    header_json = json.dumps(header).encode("utf-8")
    header_len = len(header_json)

    with open(output_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", FORMAT_VERSION))
        f.write(struct.pack("<Q", header_len))
        f.write(header_json)
        for part in body_parts:
            f.write(part)

    compressed_size = output_path.stat().st_size
    stats["compressed_bytes"] = compressed_size
    stats["ratio"] = original_size / compressed_size if compressed_size > 0 else 0

    print(f"\nCompressed: {compressed_size / 1e9:.2f} GB")
    print(f"Ratio: {stats['ratio']:.1f}x")
    print(f"Tensors quantized: {stats['quantized']}, skipped: {stats['skipped']}")

    return stats


def decompress_model(
    input_path: str,
    output_path: Optional[str] = None,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """
    Decompress a .tqz file back to PyTorch tensors.

    Args:
        input_path:  path to .tqz compressed file
        output_path: optional path to save as .safetensors
        device:      target device

    Returns:
        dict of tensor_name → torch.Tensor
    """
    input_path = Path(input_path)

    with open(input_path, "rb") as f:
        magic = f.read(4)
        assert magic == MAGIC, f"Invalid file: expected TQNT magic, got {magic}"

        version = struct.unpack("<I", f.read(4))[0]
        assert version == FORMAT_VERSION

        header_len = struct.unpack("<Q", f.read(8))[0]
        header_json = f.read(header_len)
        header = json.loads(header_json)
        body = f.read()

    tensors = {}
    bit_width = header["bit_width"]
    mode = header["mode"]
    seed = header["seed"]

    for name, meta in tqdm(header["tensors"].items(), desc="Decompressing"):
        shape = tuple(meta["shape"])

        if not meta["quantized"]:
            # fp16 tensor
            offset = meta["offset"]
            nbytes = meta["nbytes"]
            arr = np.frombuffer(body[offset:offset + nbytes], dtype=np.float16).reshape(shape)
            tensors[name] = torch.from_numpy(arr.copy()).float().to(device)
            continue

        # Quantized tensor
        n = 1
        for s in shape[:-1]:
            n *= s
        d = shape[-1]

        # Load block norms if present
        bns = meta.get("block_norms_size", 0)
        block_norms = None
        if bns > 0:
            bno = meta["block_norms_offset"]
            block_norms = np.frombuffer(body[bno:bno + bns], dtype=np.float32).copy()
            bs = meta.get("block_size", 0)
            if bs > 0:
                block_norms = block_norms.reshape(n, -1)

        if meta["mode"] == "mse":
            idx_data = body[meta["offset"]:meta["offset"] + meta["nbytes"]]
            indices = _unpack_indices(idx_data, meta["bit_width"], n * d).reshape(n, d)

            cb_data = body[meta["codebook_offset"]:meta["codebook_offset"] + meta["codebook_size"]]
            codebook = np.frombuffer(cb_data, dtype=np.float32).copy()

            norms_data = body[meta["norms_offset"]:meta["norms_offset"] + meta["norms_size"]]
            norms = np.frombuffer(norms_data, dtype=np.float32).copy()

            rot_strat = meta.get("rotation_strategy", "auto")
            bs = meta.get("block_size", 0)
            quantizer = TurboQuantMSE(d, meta["bit_width"], meta["seed"], rot_strat)
            quantizer.block_size = bs
            from turboquant.core import QuantizedMSE
            q = QuantizedMSE(
                indices=indices, rotation_seed=meta["seed"],
                rotation_strategy=rot_strat,
                codebook=codebook, norms=norms, dim=d, bit_width=meta["bit_width"],
                block_size=bs, block_norms=block_norms,
            )
            x_hat = quantizer.dequantize(q)

        else:  # prod
            mse_bw = meta["bit_width"] - 1
            idx_data = body[meta["offset"]:meta["offset"] + meta["nbytes"]]
            indices = _unpack_indices(idx_data, mse_bw, n * d).reshape(n, d)

            cb_data = body[meta["codebook_offset"]:meta["codebook_offset"] + meta["codebook_size"]]
            codebook = np.frombuffer(cb_data, dtype=np.float32).copy()

            norms_data = body[meta["norms_offset"]:meta["norms_offset"] + meta["norms_size"]]
            norms = np.frombuffer(norms_data, dtype=np.float32).copy()

            qjl_data = body[meta["qjl_offset"]:meta["qjl_offset"] + meta["qjl_size"]]
            qjl_packed = np.frombuffer(qjl_data, dtype=np.uint8).copy().reshape(n, -1)

            rnorms_data = body[meta["residual_norms_offset"]:meta["residual_norms_offset"] + meta["residual_norms_size"]]
            residual_norms = np.frombuffer(rnorms_data, dtype=np.float32).copy()

            rot_strat = meta.get("rotation_strategy", "auto")
            bs = meta.get("block_size", 0)
            from turboquant.core import QuantizedProd
            q = QuantizedProd(
                mse_indices=indices, qjl_signs=qjl_packed,
                residual_norms=residual_norms,
                rotation_seed=meta["seed"], rotation_strategy=rot_strat,
                projection_seed=meta.get("proj_seed", 137),
                codebook=codebook, norms=norms, dim=d, bit_width=meta["bit_width"],
                block_size=bs, block_norms=block_norms,
            )
            quantizer = TurboQuantProd(d, meta["bit_width"], meta["seed"],
                                       meta.get("proj_seed", 137), rotation_strategy=rot_strat)
            x_hat = quantizer.dequantize(q)

        tensors[name] = torch.from_numpy(x_hat).float().reshape(shape).to(device)

    # Optionally save as safetensors
    if output_path:
        try:
            from safetensors.torch import save_file
            save_file(tensors, output_path)
            print(f"Saved decompressed model to {output_path}")
        except ImportError:
            torch.save(tensors, output_path)
            print(f"Saved decompressed model to {output_path} (PyTorch format)")

    return tensors


def _load_tensors(path: Path) -> dict[str, torch.Tensor]:
    """Load tensors from safetensors or PyTorch format."""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    elif path.suffix in (".bin", ".pt", ".pth"):
        data = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(data, dict):
            return data
        raise ValueError(f"Expected dict of tensors, got {type(data)}")
    else:
        raise ValueError(f"Unsupported format: {path.suffix}. Use .safetensors, .bin, or .pt")
