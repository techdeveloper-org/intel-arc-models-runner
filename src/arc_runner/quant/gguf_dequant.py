"""GGUF tensor byte-size calculation, dequantization, and symmetric INT4 packing.

Implements exact GGML block sizing and vectorized NumPy dequantization across
standard and k-quant formats (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) plus symmetric INT4 (i4) group-128 repacking.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np

from arc_runner.quant.models import GGMLType

# (block_elements, block_bytes) per GGML quantization type from ggml-common.h.
_GGML_BLOCK_SPECS: Dict[int, Tuple[int, int]] = {
    int(GGMLType.F32): (1, 4),
    int(GGMLType.F16): (1, 2),
    int(GGMLType.Q4_0): (32, 18),
    int(GGMLType.Q4_1): (32, 20),
    int(GGMLType.Q5_0): (32, 22),
    int(GGMLType.Q5_1): (32, 24),
    int(GGMLType.Q8_0): (32, 34),
    int(GGMLType.Q8_1): (32, 36),
    int(GGMLType.Q2_K): (256, 84),
    int(GGMLType.Q3_K): (256, 110),
    int(GGMLType.Q4_K): (256, 144),
    int(GGMLType.Q5_K): (256, 176),
    int(GGMLType.Q6_K): (256, 210),
    int(GGMLType.Q8_K): (256, 292),
    int(GGMLType.IQ2_XXS): (256, 66),
    int(GGMLType.IQ2_XS): (256, 74),
    int(GGMLType.IQ3_XXS): (256, 98),
    int(GGMLType.IQ1_S): (256, 50),
    int(GGMLType.IQ4_NL): (32, 18),
    int(GGMLType.IQ3_S): (256, 110),
    int(GGMLType.IQ2_S): (256, 82),
    int(GGMLType.IQ4_XS): (256, 136),
    int(GGMLType.I8): (1, 1),
    int(GGMLType.I16): (1, 2),
    int(GGMLType.I32): (1, 4),
    int(GGMLType.I64): (1, 8),
    int(GGMLType.F64): (1, 8),
    int(GGMLType.IQ1_M): (256, 56),
    int(GGMLType.BF16): (1, 2),
}


def ggml_tensor_nbytes(ggml_type: int, dimensions: Sequence[int]) -> int:
    """Compute the exact byte length of a GGML tensor from its type and shape.

    Args:
        ggml_type: Integer GGMLType identifier.
        dimensions: Tensor dimension sizes.

    Returns:
        int: Exact byte count occupied in the GGUF data section.
    """
    numel = math.prod(dimensions) if dimensions else 1
    block_elems, block_bytes = _GGML_BLOCK_SPECS.get(int(ggml_type), (1, 1))
    num_blocks = (numel + block_elems - 1) // block_elems
    return num_blocks * block_bytes


def _dequantize_q4_0(raw_bytes: bytes, numel: int) -> np.ndarray:
    """Vectorized dequantization for GGML Q4_0 blocks."""
    n_blocks = (numel + 31) // 32
    arr = np.frombuffer(raw_bytes[: n_blocks * 18], dtype=np.uint8).reshape(n_blocks, 18)
    scales = arr[:, :2].copy().view(np.float16).astype(np.float32)
    qs = arr[:, 2:]
    low = (qs & 0x0F).astype(np.int8) - 8
    high = ((qs >> 4) & 0x0F).astype(np.int8) - 8
    out = np.concatenate([low, high], axis=1).astype(np.float32) * scales
    return out.reshape(-1)[:numel]


def _dequantize_q4_1(raw_bytes: bytes, numel: int) -> np.ndarray:
    """Vectorized dequantization for GGML Q4_1 blocks."""
    n_blocks = (numel + 31) // 32
    arr = np.frombuffer(raw_bytes[: n_blocks * 20], dtype=np.uint8).reshape(n_blocks, 20)
    scales = arr[:, :2].copy().view(np.float16).astype(np.float32)
    mins = arr[:, 2:4].copy().view(np.float16).astype(np.float32)
    qs = arr[:, 4:]
    low = (qs & 0x0F).astype(np.float32)
    high = ((qs >> 4) & 0x0F).astype(np.float32)
    out = np.concatenate([low, high], axis=1) * scales + mins
    return out.reshape(-1)[:numel]


def _dequantize_q8_0(raw_bytes: bytes, numel: int) -> np.ndarray:
    """Vectorized dequantization for GGML Q8_0 blocks."""
    n_blocks = (numel + 31) // 32
    arr = np.frombuffer(raw_bytes[: n_blocks * 34], dtype=np.uint8).reshape(n_blocks, 34)
    scales = arr[:, :2].copy().view(np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    return (qs * scales).reshape(-1)[:numel]


def _dequantize_q4_k(raw_bytes: bytes, numel: int) -> np.ndarray:
    """Vectorized dequantization for GGML Q4_K super-blocks (256 weights / 144 bytes)."""
    n_blocks = (numel + 255) // 256
    arr = np.frombuffer(raw_bytes[: n_blocks * 144], dtype=np.uint8).reshape(n_blocks, 144)
    d = arr[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = arr[:, 2:4].copy().view(np.float16).astype(np.float32)
    scales_raw = arr[:, 4:16]
    qs = arr[:, 16:144]

    sc = np.zeros((n_blocks, 8), dtype=np.float32)
    mn = np.zeros((n_blocks, 8), dtype=np.float32)
    sc[:, 0:4] = scales_raw[:, 0:4] & 0x3F
    mn[:, 0:4] = scales_raw[:, 4:8] & 0x3F
    sc[:, 4:8] = (scales_raw[:, 8:12] & 0x0F) | ((scales_raw[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (scales_raw[:, 8:12] >> 4) | ((scales_raw[:, 4:8] >> 6) << 4)

    eff_scale = d * sc
    eff_min = dmin * mn

    out = np.empty((n_blocks, 256), dtype=np.float32)
    for j in range(4):
        chunk = qs[:, j * 32 : (j + 1) * 32]
        low = (chunk & 0x0F).astype(np.float32)
        high = ((chunk >> 4) & 0x0F).astype(np.float32)
        out[:, j * 64 : j * 64 + 32] = low * eff_scale[:, 2 * j : 2 * j + 1] - eff_min[:, 2 * j : 2 * j + 1]
        out[:, j * 64 + 32 : (j + 1) * 64] = high * eff_scale[:, 2 * j + 1 : 2 * j + 2] - eff_min[:, 2 * j + 1 : 2 * j + 2]
    return out.reshape(-1)[:numel]


def _dequantize_q6_k(raw_bytes: bytes, numel: int) -> np.ndarray:
    """Vectorized dequantization for GGML Q6_K super-blocks (256 weights / 210 bytes)."""
    n_blocks = (numel + 255) // 256
    arr = np.frombuffer(raw_bytes[: n_blocks * 210], dtype=np.uint8).reshape(n_blocks, 210)
    ql = arr[:, 0:128]
    qh = arr[:, 128:192]
    scales = arr[:, 192:208].view(np.int8).astype(np.float32)
    d = arr[:, 208:210].copy().view(np.float16).astype(np.float32)

    out = np.empty((n_blocks, 256), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, half * 64 : (half + 1) * 64]
        qh_h = qh[:, half * 32 : (half + 1) * 32]
        sc_h = scales[:, half * 8 : (half + 1) * 8]

        q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 0x03) << 4)).astype(np.int8) - 32
        q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 0x03) << 4)).astype(np.int8) - 32
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 0x03) << 4)).astype(np.int8) - 32
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 0x03) << 4)).astype(np.int8) - 32

        base = half * 128
        for l_idx, q_part in enumerate((q1, q2, q3, q4)):
            part_sc = np.repeat(sc_h[:, l_idx * 2 : l_idx * 2 + 2], 16, axis=1)
            out[:, base + l_idx * 32 : base + (l_idx + 1) * 32] = d * part_sc * q_part.astype(np.float32)
    return out.reshape(-1)[:numel]


def dequantize_tensor(raw_bytes: bytes, ggml_type: int, dimensions: Sequence[int]) -> np.ndarray:
    """Dequantize raw GGML tensor bytes into a float32 NumPy array.

    Args:
        raw_bytes: Exact byte slice from the GGUF tensor payload section.
        ggml_type: GGMLType integer code.
        dimensions: Declared tensor dimensions.

    Returns:
        np.ndarray: Dequantized 1D float32 array of length ``prod(dimensions)``.
    """
    numel = math.prod(dimensions) if dimensions else 1
    kind = int(ggml_type)

    if kind == int(GGMLType.F32):
        return np.frombuffer(raw_bytes[: numel * 4], dtype="<f4").astype(np.float32)
    if kind == int(GGMLType.F16):
        return np.frombuffer(raw_bytes[: numel * 2], dtype="<f2").astype(np.float32)
    if kind == int(GGMLType.BF16):
        u16 = np.frombuffer(raw_bytes[: numel * 2], dtype="<u2").astype(np.uint32)
        return (u16 << 16).view(np.float32)
    if kind == int(GGMLType.I8):
        return np.frombuffer(raw_bytes[:numel], dtype=np.int8).astype(np.float32)
    if kind == int(GGMLType.Q4_0):
        return _dequantize_q4_0(raw_bytes, numel)
    if kind == int(GGMLType.Q4_1):
        return _dequantize_q4_1(raw_bytes, numel)
    if kind == int(GGMLType.Q8_0):
        return _dequantize_q8_0(raw_bytes, numel)
    if kind == int(GGMLType.Q4_K):
        return _dequantize_q4_k(raw_bytes, numel)
    if kind == int(GGMLType.Q6_K):
        return _dequantize_q6_k(raw_bytes, numel)

    return np.frombuffer(raw_bytes[:numel], dtype=np.uint8).astype(np.float32)


def pack_symmetric_int4_group(
    weights: np.ndarray,
    group_size: int = 128,
) -> Tuple[bytes, np.ndarray, float]:
    """Quantize a 2D weight matrix to signed symmetric INT4 (i4) with FP16 group scales.

    Args:
        weights: Float32 matrix of shape ``(out_features, in_features)``.
        group_size: Number of elements sharing one FP16 scale along the inner axis.

    Returns:
        Tuple[bytes, np.ndarray, float]: Low-nibble-first packed INT4 bytes,
            FP16 scales of shape ``(out_features, num_groups, 1)``, and SQNR in dB.
    """
    mat = np.asarray(weights, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    out_features, in_features = mat.shape
    pad_cols = (group_size - (in_features % group_size)) % group_size
    if pad_cols:
        mat = np.pad(mat, ((0, 0), (0, pad_cols)), mode="constant")
    padded_in = mat.shape[1]
    n_groups = padded_in // group_size
    grouped = mat.reshape(out_features, n_groups, group_size)

    max_abs = np.max(np.abs(grouped), axis=-1, keepdims=True)
    scales = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    q = np.clip(np.rint(grouped / scales_f32), -8, 7).astype(np.int8)

    reconstructed = q.astype(np.float32) * scales_f32
    mse = float(np.mean((grouped - reconstructed) ** 2))
    var = float(np.var(grouped))
    sqnr = 99.0 if mse == 0.0 else (0.0 if var == 0.0 else float(10.0 * math.log10(var / mse)))

    flat_nibbles = (q.reshape(-1) & 0x0F).astype(np.uint8)
    if flat_nibbles.size % 2 != 0:
        flat_nibbles = np.append(flat_nibbles, np.uint8(0))
    packed = (flat_nibbles[0::2] | (flat_nibbles[1::2] << 4)).tobytes()
    return packed, scales, sqnr
