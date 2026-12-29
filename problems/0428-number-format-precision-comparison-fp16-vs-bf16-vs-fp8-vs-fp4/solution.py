import numpy as np
from math import copysign, frexp, isfinite
def compare_formats(values):
    """
    Simulate quantizing FP32 values to FP16, BF16, FP8_E4M3, and FP4_E2M1 formats.
    
    Args:
        values: list or numpy array of float values
    
    Returns:
        dict mapping format name to dict with keys:
            'max_representable', 'min_positive_normal', 'quantized',
            'max_abs_error', 'mean_abs_error'
    """
    xs = [float(x) for x in values]
    fp4_levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)

    def summarize(quantized, max_value, min_normal):
        errors = [abs(x - y) for x, y in zip(xs, quantized) if isfinite(y)]
        return {
            "max_representable": max_value,
            "min_positive_normal": min_normal,
            "quantized": quantized,
            "max_abs_error": round(max(errors, default=0.0), 6),
            "mean_abs_error": round(sum(errors) / len(xs), 6) if xs else 0.0,
        }

    def quantize_float(mantissa_bits, max_value, min_normal, saturate):
        ys = []
        for x in xs:
            magnitude = abs(x)
            if magnitude > max_value:
                y = max_value if saturate else float("inf")
            elif magnitude < min_normal:
                y = 0.0
            else:
                _, exp = frexp(magnitude)
                step = 2.0 ** (exp - 1 - mantissa_bits)
                y = min(round(magnitude / step) * step, max_value)
            ys.append(copysign(y, x))
        return summarize(ys, max_value, min_normal)

    fp4 = [
        copysign(min(fp4_levels, key=lambda v: abs(abs(x) - v)), x)
        for x in xs
    ]
    return {
        "fp16": quantize_float(10, 65504.0, 2.0**-14, False),
        "bf16": quantize_float(7, (2 - 2.0**-7) * 2.0**127, 2.0**-126, False),
        "fp8_e4m3": quantize_float(3, 448.0, 2.0**-6, True),
        "fp4_e2m1": summarize(fp4, fp4_levels[-1], 1.0),
    }