"""
TurboQuant — Near-optimal vector quantization for LLM compression.

Implementation of arXiv 2504.19874:
  "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
  by Zandieh, Daliri, Hadian & Mirrokni (Google Research / DeepMind, 2025)

Two quantization modes:
  - TurboQuantMSE:  minimizes reconstruction MSE (Algorithm 1)
  - TurboQuantProd: unbiased inner-product preservation (Algorithm 2)
"""

from turboquant.core import TurboQuantMSE, TurboQuantProd
from turboquant.compress import compress_model, decompress_model

__version__ = "0.1.0"
__all__ = ["TurboQuantMSE", "TurboQuantProd", "compress_model", "decompress_model"]
