import numpy as np

def per_channel_quantize(weight: np.ndarray, bits: int = 8) -> tuple:
    """
    Perform symmetric per-channel post-training quantization.

    Args:
        weight: Weight matrix of shape (out_channels, in_features)
        bits: Target bit-width for quantization (default: 8)

    Returns:
        Tuple of (quantized_weights, scale_factors, dequantized_weights)
        - quantized_weights: int array of shape (out_channels, in_features)
        - scale_factors: float array of shape (out_channels,)
        - dequantized_weights: float array of shape (out_channels, in_features)
    """
    if bits < 2:
        raise ValueError("bits must be at least 2")

    qmin = -(1 << (bits - 1))
    qmax = -qmin - 1

    abs_max = np.max(np.abs(weight), axis=1, initial=0.0)
    scales = np.where(abs_max == 0, 1.0, abs_max / qmax)

    quantized = np.rint(weight / scales[:, None])
    quantized = np.clip(quantized, qmin, qmax).astype(np.int64)
    dequantized = quantized * scales[:, None]

    return quantized, scales, dequantized