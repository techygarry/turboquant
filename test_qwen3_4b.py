"""
Comprehensive test: Compress Qwen3-4B with TurboQuant and evaluate quality.

Tests:
  1. Compress at 2-bit and 4-bit
  2. Tensor-level MSE and cosine similarity
  3. Text generation comparison (original vs compressed)
  4. Perplexity on sample texts
  5. Compression ratios and speed
"""

import os
import sys
import time
import json
import numpy as np
import torch
from pathlib import Path
from safetensors.torch import load_file

MODEL_DIR = Path(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/"
))
# Find the snapshot directory
SNAPSHOT = next(MODEL_DIR.iterdir())
OUTPUT_DIR = Path("/tmp/turboquant_qwen3_4b")
OUTPUT_DIR.mkdir(exist_ok=True)


def get_model_files():
    return sorted(SNAPSHOT.glob("*.safetensors"))


def test_1_compress():
    """Compress all shards at 2-bit and 4-bit."""
    from turboquant.compress import compress_model

    model_files = get_model_files()
    print(f"\n{'='*60}")
    print(f"TEST 1: Compression")
    print(f"{'='*60}")
    print(f"Model: Qwen3-4B ({len(model_files)} shards)")

    total_original = 0
    for mf in model_files:
        total_original += mf.stat().st_size
    print(f"Original total: {total_original / 1e9:.2f} GB\n")

    for bits in [2, 4]:
        print(f"--- {bits}-bit MSE compression ---")
        total_compressed = 0
        t_total = 0

        for mf in model_files:
            out = OUTPUT_DIR / f"{mf.stem}.{bits}bit.tqz"
            t0 = time.time()
            stats = compress_model(str(mf), str(out), bit_width=bits, mode="mse")
            elapsed = time.time() - t0
            t_total += elapsed
            total_compressed += out.stat().st_size
            print(f"  {mf.name}: {elapsed:.1f}s, "
                  f"{stats['quantized']} quantized, {stats['skipped']} skipped")

        ratio = total_original / total_compressed
        print(f"  Total compressed: {total_compressed / 1e9:.2f} GB")
        print(f"  Compression ratio: {ratio:.1f}x")
        print(f"  Total time: {t_total:.1f}s\n")


def test_2_tensor_quality():
    """Compare tensor-level quality for 2-bit and 4-bit."""
    from turboquant.compress import decompress_model

    print(f"\n{'='*60}")
    print(f"TEST 2: Tensor-level Quality")
    print(f"{'='*60}")

    model_files = get_model_files()

    for bits in [2, 4]:
        print(f"\n--- {bits}-bit reconstruction quality ---")
        print(f"{'Tensor':<55} {'MSE':>8} {'CosSim':>8} {'RelErr':>8}")
        print("─" * 83)

        all_mse = []
        all_cos = []

        for mf in model_files:
            tqz = OUTPUT_DIR / f"{mf.stem}.{bits}bit.tqz"
            if not tqz.exists():
                continue

            original = load_file(str(mf))
            restored = decompress_model(str(tqz))

            for name in sorted(original.keys()):
                orig = original[name].float()
                rest = restored[name].float()

                if orig.numel() < 64:
                    continue

                mse = float(torch.mean((orig - rest) ** 2))
                cos = float(torch.nn.functional.cosine_similarity(
                    orig.flatten().unsqueeze(0), rest.flatten().unsqueeze(0)
                ))
                rel = float(torch.norm(orig - rest) / torch.norm(orig))

                all_mse.append(mse)
                all_cos.append(cos)

                short_name = name if len(name) <= 53 else "…" + name[-52:]
                print(f"  {short_name:<53} {mse:>8.4f} {cos:>8.4f} {rel:>8.4f}")

            del original, restored

        if all_mse:
            print(f"\n  AVERAGE{'':<44} {np.mean(all_mse):>8.4f} {np.mean(all_cos):>8.4f}")


def test_3_generation():
    """Compare text generation between original and compressed models."""
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"\n{'='*60}")
    print(f"TEST 3: Text Generation Comparison")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(str(SNAPSHOT))

    # Load original model
    print("\nLoading original model...")
    model_orig = AutoModelForCausalLM.from_pretrained(
        str(SNAPSHOT), torch_dtype=torch.float32, device_map="cpu"
    )
    model_orig.eval()

    prompts = [
        "The capital of France is",
        "def fibonacci(n):",
        "In quantum physics, entanglement refers to",
        "The best way to learn programming is",
    ]

    print("\nOriginal model outputs:")
    orig_outputs = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model_orig.generate(
                **inputs, max_new_tokens=40, do_sample=False,
                temperature=1.0, top_p=1.0
            )
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        orig_outputs.append(text)
        print(f"  [{prompt}] → {text[len(prompt):len(prompt)+80]}...")

    # Save original logits for comparison
    test_input = tokenizer("The meaning of life is", return_tensors="pt")
    with torch.no_grad():
        orig_logits = model_orig(**test_input).logits.clone()

    # Now replace weights with compressed versions
    from turboquant.compress import decompress_model

    for bits in [4, 2]:
        print(f"\n--- {bits}-bit compressed model outputs ---")
        # Load compressed weights
        state_dict = {}
        for mf in get_model_files():
            tqz = OUTPUT_DIR / f"{mf.stem}.{bits}bit.tqz"
            if tqz.exists():
                restored = decompress_model(str(tqz))
                state_dict.update(restored)
                del restored

        # Load into model
        model_comp = AutoModelForCausalLM.from_pretrained(
            str(SNAPSHOT), torch_dtype=torch.float32, device_map="cpu",
            state_dict=state_dict,
        )
        model_comp.eval()

        for i, prompt in enumerate(prompts):
            inputs = tokenizer(prompt, return_tensors="pt")
            with torch.no_grad():
                out = model_comp.generate(
                    **inputs, max_new_tokens=40, do_sample=False,
                    temperature=1.0, top_p=1.0
                )
            text = tokenizer.decode(out[0], skip_special_tokens=True)
            print(f"  [{prompt}] → {text[len(prompt):len(prompt)+80]}...")

        # Compare logits
        with torch.no_grad():
            comp_logits = model_comp(**test_input).logits

        logit_mse = float(torch.mean((orig_logits - comp_logits) ** 2))
        logit_cos = float(torch.nn.functional.cosine_similarity(
            orig_logits.flatten().unsqueeze(0), comp_logits.flatten().unsqueeze(0)
        ))
        top_orig = torch.argmax(orig_logits[0, -1])
        top_comp = torch.argmax(comp_logits[0, -1])
        top_match = top_orig == top_comp

        print(f"\n  Logit MSE: {logit_mse:.4f}")
        print(f"  Logit cosine sim: {logit_cos:.6f}")
        print(f"  Top-1 token match: {top_match} "
              f"(orig={tokenizer.decode([top_orig])!r}, "
              f"comp={tokenizer.decode([top_comp])!r})")

        del model_comp, state_dict

    del model_orig


def test_4_perplexity():
    """Compute pseudo-perplexity on sample texts."""
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"\n{'='*60}")
    print(f"TEST 4: Perplexity Comparison")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(str(SNAPSHOT))

    test_texts = [
        "The transformer architecture was introduced in the paper 'Attention is All You Need' "
        "by Vaswani et al. in 2017. It revolutionized natural language processing by replacing "
        "recurrent neural networks with self-attention mechanisms.",

        "Python is a high-level programming language known for its simplicity and readability. "
        "It supports multiple programming paradigms including procedural, object-oriented, and "
        "functional programming styles.",

        "Quantum computing leverages quantum mechanical phenomena such as superposition and "
        "entanglement to process information. Unlike classical bits, quantum bits or qubits "
        "can exist in multiple states simultaneously.",
    ]

    def compute_perplexity(model, texts):
        total_loss = 0
        total_tokens = 0
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                outputs = model(**inputs, labels=inputs["input_ids"])
                total_loss += outputs.loss.item() * inputs["input_ids"].shape[1]
                total_tokens += inputs["input_ids"].shape[1]
        return float(np.exp(total_loss / total_tokens))

    # Original model
    print("\nLoading original model...")
    model = AutoModelForCausalLM.from_pretrained(
        str(SNAPSHOT), torch_dtype=torch.float32, device_map="cpu"
    )
    model.eval()
    ppl_orig = compute_perplexity(model, test_texts)
    print(f"  Original perplexity: {ppl_orig:.2f}")
    del model

    # Compressed models
    from turboquant.compress import decompress_model

    for bits in [4, 2]:
        state_dict = {}
        for mf in get_model_files():
            tqz = OUTPUT_DIR / f"{mf.stem}.{bits}bit.tqz"
            if tqz.exists():
                restored = decompress_model(str(tqz))
                state_dict.update(restored)
                del restored

        model = AutoModelForCausalLM.from_pretrained(
            str(SNAPSHOT), torch_dtype=torch.float32, device_map="cpu",
            state_dict=state_dict,
        )
        model.eval()
        ppl_comp = compute_perplexity(model, test_texts)
        ppl_increase = (ppl_comp - ppl_orig) / ppl_orig * 100
        print(f"  {bits}-bit perplexity: {ppl_comp:.2f} ({ppl_increase:+.1f}%)")
        del model, state_dict


def test_5_summary():
    """Print final summary."""
    print(f"\n{'='*60}")
    print(f"TEST 5: Compression Summary")
    print(f"{'='*60}")

    model_files = get_model_files()
    total_original = sum(mf.stat().st_size for mf in model_files)

    for bits in [2, 4]:
        compressed_files = list(OUTPUT_DIR.glob(f"*.{bits}bit.tqz"))
        if not compressed_files:
            continue
        total_compressed = sum(f.stat().st_size for f in compressed_files)
        ratio = total_original / total_compressed
        savings = (1 - total_compressed / total_original) * 100
        print(f"\n  {bits}-bit MSE:")
        print(f"    Original:   {total_original / 1e9:.2f} GB")
        print(f"    Compressed: {total_compressed / 1e9:.2f} GB")
        print(f"    Ratio:      {ratio:.1f}x")
        print(f"    Savings:    {savings:.1f}%")


if __name__ == "__main__":
    # Run tests in order
    test_1_compress()
    test_2_tensor_quality()
    test_3_generation()
    test_4_perplexity()
    test_5_summary()
