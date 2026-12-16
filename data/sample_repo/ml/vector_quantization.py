"""Scalar int8 vector quantization to compress dense embedding memory footprint."""

from __future__ import annotations

import numpy as np


class Int8ScalarQuantizer:
    """Compress float32 embeddings 4x into signed int8 using min-max affine scaling."""

    def __init__(self) -> None:
        self.mins: np.ndarray | None = None
        self.scales: np.ndarray | None = None

    def fit_transform(self, vectors: np.ndarray) -> np.ndarray:
        """Calibrate per-dimension ranges and quantize vectors to int8."""
        self.mins = vectors.min(axis=0)
        maxs = vectors.max(axis=0)
        self.scales = np.maximum((maxs - self.mins) / 255.0, 1e-8)
        scaled = np.round((vectors - self.mins) / self.scales) - 128.0
        return np.clip(scaled, -128, 127).astype(np.int8)

    def dequantize(self, quantized: np.ndarray) -> np.ndarray:
        """Reconstruct approximate float32 embeddings from int8 storage."""
        assert self.mins is not None and self.scales is not None
        return (quantized.astype(np.float32) + 128.0) * self.scales + self.mins
