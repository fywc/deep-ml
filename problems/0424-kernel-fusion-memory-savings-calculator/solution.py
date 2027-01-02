def kernel_fusion_savings(input_elements: int, operations: list, dtype_bytes: int = 4, memory_bandwidth_gbps: float = None) -> dict:
    """
    Calculate memory traffic savings from fusing a chain of GPU kernel operations.
    
    Args:
        input_elements: Number of elements in the initial input tensor
        operations: List of dicts with 'output_elements' and optional 'extra_param_elements'
        dtype_bytes: Bytes per element (default: 4 for float32)
        memory_bandwidth_gbps: Optional GPU memory bandwidth in GB/s
    
    Returns:
        Dict with memory traffic analysis and optional timing estimates
    """
    current_elements = input_elements
    extra_elements = 0
    unfused_elements = 0

    for operation in operations:
        params = operation.get("extra_param_elements", 0)
        output_elements = operation["output_elements"]

        unfused_elements += current_elements + params + output_elements
        extra_elements += params
        current_elements = output_elements

    fused_elements = (
        input_elements + extra_elements + current_elements
        if operations else 0
    )
    unfused_bytes = unfused_elements * dtype_bytes
    fused_bytes = fused_elements * dtype_bytes
    saved_bytes = unfused_bytes - fused_bytes

    result = {
        "unfused_memory_bytes": unfused_bytes,
        "fused_memory_bytes": fused_bytes,
        "memory_saved_bytes": saved_bytes,
        "savings_percent": (
            round(100 * saved_bytes / unfused_bytes, 2)
            if unfused_bytes else 0.0
        ),
    }

    if memory_bandwidth_gbps is not None:
        bandwidth = memory_bandwidth_gbps * 10**9
        result["unfused_time_ms"] = round(unfused_bytes / bandwidth * 1000, 4)
        result["fused_time_ms"] = round(fused_bytes / bandwidth * 1000, 4)

        if fused_bytes:
            result["speedup"] = round(unfused_bytes / fused_bytes, 4)
        else:
            result["speedup"] = float("inf") if unfused_bytes else 1.0

    return result