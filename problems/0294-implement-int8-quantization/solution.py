import numpy as np

def int8_quantize(x: list[float]) -> dict:
    """
    Perform symmetric INT8 quantization on a floating-point array.
    
    Args:
        x: Input list of floating-point values
        
    Returns:
        Dictionary with 'quantized', 'scale', and 'dequantized' keys
    """
    # Your code here
    values = np.asarray(x, dtype=np.float32)
    abs_max = float(np.max(np.abs(values), initial=0.0))
    scale = np.float32(abs_max / 127 if abs_max else 1.0)

    quantized = np.clip(np.rint(values / scale), -127, 127).astype(np.int8)
    dequantized = quantized.astype(np.float32) * scale

    return {
        "quantized": quantized.tolist(),
        "scale": round(float(scale), 6),
        "dequantized": [round(float(value), 4) for value in dequantized],
    }