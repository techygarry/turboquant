"""
TurboQuant CLI — compress and decompress LLM model files.

Usage:
    turboquant compress model.safetensors -o model.tqz -b 2
    turboquant decompress model.tqz -o model_restored.safetensors
    turboquant benchmark --dim 1024 --bits 2
    turboquant info model.tqz
"""

import click
import json
import struct
import time
import numpy as np
from pathlib import Path


@click.group()
@click.version_option(version="0.1.0")
def main():
    """TurboQuant — Near-optimal LLM compression (arXiv 2504.19874)"""
    pass


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("-o", "--output", "output_path", type=click.Path(), default=None,
              help="Output .tqz file path")
@click.option("-b", "--bits", "bit_width", type=int, default=2,
              help="Bits per coordinate (1-8, default: 2)")
@click.option("-m", "--mode", type=click.Choice(["mse", "prod"]), default="mse",
              help="Quantization mode (default: mse)")
@click.option("--seed", type=int, default=42, help="Random seed")
@click.option("--skip", multiple=True, default=("layernorm", "layer_norm", "ln_", "bias", "embed"),
              help="Tensor name patterns to skip (kept fp16)")
def compress(input_path, output_path, bit_width, mode, seed, skip):
    """Compress a model file using TurboQuant."""
    from turboquant.compress import compress_model

    if output_path is None:
        p = Path(input_path)
        output_path = str(p.with_suffix(f".{bit_width}bit.tqz"))

    if mode == "prod" and bit_width < 2:
        raise click.BadParameter("prod mode requires bit_width >= 2")

    click.echo(f"Compressing {input_path}")
    click.echo(f"  Mode: {mode}, Bits: {bit_width}, Seed: {seed}")
    click.echo(f"  Skip patterns: {list(skip)}")
    click.echo()

    t0 = time.time()
    stats = compress_model(input_path, output_path, bit_width, mode, seed, list(skip))
    elapsed = time.time() - t0

    click.echo(f"\nDone in {elapsed:.1f}s")
    click.echo(f"Output: {output_path}")


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("-o", "--output", "output_path", type=click.Path(), default=None,
              help="Output .safetensors file path")
@click.option("--device", default="cpu", help="Target device (cpu, cuda, mps)")
def decompress(input_path, output_path, device):
    """Decompress a .tqz file back to model weights."""
    from turboquant.compress import decompress_model

    if output_path is None:
        p = Path(input_path)
        output_path = str(p.with_suffix(".safetensors"))

    click.echo(f"Decompressing {input_path}")

    t0 = time.time()
    tensors = decompress_model(input_path, output_path, device)
    elapsed = time.time() - t0

    click.echo(f"\nDone in {elapsed:.1f}s — {len(tensors)} tensors recovered")
    click.echo(f"Output: {output_path}")


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
def info(input_path):
    """Show info about a compressed .tqz file."""
    with open(input_path, "rb") as f:
        magic = f.read(4)
        if magic != b"TQNT":
            click.echo(f"Error: not a TurboQuant file (magic: {magic})", err=True)
            return

        version = struct.unpack("<I", f.read(4))[0]
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))

    file_size = Path(input_path).stat().st_size

    click.echo(f"TurboQuant v{version} — {Path(input_path).name}")
    click.echo(f"  File size:  {file_size / 1e6:.1f} MB")
    click.echo(f"  Mode:       {header['mode']}")
    click.echo(f"  Bit width:  {header['bit_width']}")
    click.echo(f"  Seed:       {header['seed']}")
    click.echo(f"  Tensors:    {len(header['tensors'])}")

    quantized = sum(1 for m in header["tensors"].values() if m["quantized"])
    skipped = len(header["tensors"]) - quantized
    click.echo(f"    Quantized: {quantized}")
    click.echo(f"    Skipped:   {skipped}")

    click.echo(f"\n  {'Tensor':<50} {'Shape':<20} {'Quantized'}")
    click.echo(f"  {'─' * 50} {'─' * 20} {'─' * 9}")
    for name, meta in header["tensors"].items():
        shape_str = str(meta["shape"])
        q_str = f"{meta['bit_width']}bit {meta['mode']}" if meta["quantized"] else "fp16"
        display_name = name if len(name) <= 48 else "…" + name[-47:]
        click.echo(f"  {display_name:<50} {shape_str:<20} {q_str}")


@main.command()
@click.option("--dim", "-d", type=int, default=1024, help="Vector dimension")
@click.option("--bits", "-b", type=int, default=2, help="Bit width")
@click.option("--n-vectors", "-n", type=int, default=1000, help="Number of vectors")
@click.option("--mode", "-m", type=click.Choice(["mse", "prod", "both"]), default="both")
def benchmark(dim, bits, n_vectors, mode):
    """Run TurboQuant benchmark and validate against paper bounds."""
    from turboquant.core import TurboQuantMSE, TurboQuantProd
    import math

    click.echo(f"TurboQuant Benchmark")
    click.echo(f"  Dimension: {dim}")
    click.echo(f"  Bit width: {bits}")
    click.echo(f"  Vectors:   {n_vectors}")
    click.echo()

    # Generate random unit vectors
    rng = np.random.RandomState(0)
    x = rng.randn(n_vectors, dim).astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x_unit = x / norms

    if mode in ("mse", "both"):
        click.echo("─── TurboQuant_MSE ───")
        q = TurboQuantMSE(dim, bits)
        t0 = time.time()
        compressed = q.quantize(x_unit)
        quant_time = time.time() - t0

        t0 = time.time()
        x_hat = q.dequantize(compressed)
        dequant_time = time.time() - t0

        mse = float(np.mean(np.sum((x_unit - x_hat) ** 2, axis=1)))

        # Paper bounds (Theorem 1)
        upper = math.sqrt(3) * math.pi / 2 * (1 / 4**bits)
        lower = 1 / 4**bits
        paper_values = {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}
        paper_mse = paper_values.get(bits, upper)

        click.echo(f"  MSE distortion:     {mse:.6f}")
        click.echo(f"  Paper prediction:   {paper_mse:.6f}")
        click.echo(f"  Theoretical lower:  {lower:.6f}")
        click.echo(f"  Theoretical upper:  {upper:.6f}")
        click.echo(f"  Quant time:         {quant_time:.3f}s")
        click.echo(f"  Dequant time:       {dequant_time:.3f}s")
        click.echo(f"  Compression ratio:  {x_unit.nbytes / compressed.nbytes():.1f}x")
        click.echo()

    if mode in ("prod", "both") and bits >= 2:
        click.echo("─── TurboQuant_Prod ───")
        q = TurboQuantProd(dim, bits)
        t0 = time.time()
        compressed = q.quantize(x_unit)
        quant_time = time.time() - t0

        t0 = time.time()
        x_hat = q.dequantize(compressed)
        dequant_time = time.time() - t0

        # Inner product distortion: use random query vectors
        y = rng.randn(100, dim).astype(np.float32)
        y_unit = y / np.linalg.norm(y, axis=1, keepdims=True)

        true_ip = x_unit[:100] @ y_unit.T  # (100, 100)
        est_ip = x_hat[:100] @ y_unit.T

        ip_error = float(np.mean((true_ip - est_ip) ** 2))
        ip_bias = float(np.mean(est_ip - true_ip))

        # Paper bounds (Theorem 2)
        paper_ip = {2: 1.57, 3: 0.56, 4: 0.18}
        paper_val = paper_ip.get(bits, 0) / dim

        click.echo(f"  IP distortion:      {ip_error:.6f}")
        click.echo(f"  IP bias (should→0): {ip_bias:.6f}")
        click.echo(f"  Paper D_prod:       {paper_val:.6f}")
        click.echo(f"  Quant time:         {quant_time:.3f}s")
        click.echo(f"  Dequant time:       {dequant_time:.3f}s")
        click.echo()


@main.command()
@click.argument("model_id")
@click.option("-o", "--output", "output_path", type=click.Path(), default=None)
@click.option("-b", "--bits", "bit_width", type=int, default=2)
@click.option("-m", "--mode", type=click.Choice(["mse", "prod"]), default="mse")
def compress_hf(model_id, output_path, bit_width, mode):
    """Compress a HuggingFace model by ID (e.g. 'meta-llama/Llama-3.2-1B')."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        click.echo("Install huggingface extras: pip install turboquant[hf]", err=True)
        return

    click.echo(f"Downloading {model_id}...")
    local_dir = snapshot_download(model_id, allow_patterns=["*.safetensors", "*.bin"])

    # Find model files
    model_files = list(Path(local_dir).glob("*.safetensors"))
    if not model_files:
        model_files = list(Path(local_dir).glob("*.bin"))
    if not model_files:
        click.echo("No model files found!", err=True)
        return

    from turboquant.compress import compress_model

    for mf in model_files:
        if output_path is None:
            out = str(mf.with_suffix(f".{bit_width}bit.tqz"))
        else:
            out = output_path

        click.echo(f"\nCompressing {mf.name}...")
        compress_model(str(mf), out, bit_width, mode)


if __name__ == "__main__":
    main()
