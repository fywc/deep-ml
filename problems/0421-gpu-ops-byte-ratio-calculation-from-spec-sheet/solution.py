import torch

def gpu_ops_byte_ratio(tflops_tensor: torch.Tensor, bandwidth_gbps: float) -> torch.Tensor:
    """
    Compute the ops:byte ratio (ridge point) for each precision format
    from GPU hardware specifications.

    Args:
        tflops_tensor: 1-D Tensor of peak compute throughput in TFLOPS
                       for each precision format (e.g. [FP32, FP16, INT8])
        bandwidth_gbps: Peak memory bandwidth in GB/s (scalar float)

    Returns:
        1-D Tensor of ops:byte ratios (FLOPs per byte),
        rounded to 2 decimal places, one entry per precision.
    """
    res = tflops_tensor * 1000 / bandwidth_gbps
    return res