# Cell 1
import torch

def roofline_analysis(peak_gflops: float, peak_bandwidth_gbs: float, operations: list) -> dict:
    """
    Perform Roofline Model analysis for GPU operations using PyTorch.

    Args:
        peak_gflops: Peak compute throughput in GFLOPS
        peak_bandwidth_gbs: Peak memory bandwidth in GB/s
        operations: List of dicts with keys 'name', 'flops', 'bytes'

    Returns:
        Dict with 'ridge_point' and 'operations' list containing
        per-operation analysis results.
    """
    ridge_point = peak_gflops / peak_bandwidth_gbs
    results = []

    for op in operations:
        intensity = op["flops"] / op["bytes"]
        attainable = min(peak_gflops, intensity * peak_bandwidth_gbs)

        results.append({
            "name": op["name"],
            "operational_intensity": intensity,
            "attainable_gflops": attainable,
            "bottleneck": "compute-bound" if intensity >= ridge_point else "memory-bound",
            "efficiency": attainable / peak_gflops * 100,
        })

    return {"ridge_point": ridge_point, "operations": results}