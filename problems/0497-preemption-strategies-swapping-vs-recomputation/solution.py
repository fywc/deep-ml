def evaluate_preemption(
    num_tokens_list: list,
    kv_cache_bytes_per_token: int,
    swap_bandwidth_gbps: float,
    base_flops_per_token: int,
    attn_flops_per_token_pair: int,
    compute_tflops: float
) -> dict:
    """
    Evaluate preemption strategies (swap vs recompute) for a set of requests.

    Args:
        num_tokens_list: Number of tokens processed so far for each request
        kv_cache_bytes_per_token: Bytes of KV cache stored per token
        swap_bandwidth_gbps: GPU-CPU memory bandwidth in GB/s
        base_flops_per_token: FLOPs for non-attention layers per token during recomputation
        attn_flops_per_token_pair: FLOPs for attention per token pair during recomputation
        compute_tflops: GPU compute throughput in TFLOPS

    Returns:
        Dictionary with strategies, costs, and total cost
    """
    bandwidth = swap_bandwidth_gbps * 10**9  # bytes/s
    compute_rate = compute_tflops * 10**12   # FLOPs/s

    strategies = []
    swap_costs = []
    recompute_costs = []
    total_cost = 0.0

    for n in num_tokens_list:
        swap_ms = (2 * n * kv_cache_bytes_per_token / bandwidth) * 1000
        flops = n * base_flops_per_token + n**2 * attn_flops_per_token_pair
        recompute_ms = (flops / compute_rate) * 1000

        rounded_swap = round(swap_ms, 4)
        rounded_recompute = round(recompute_ms, 4)
        swap_costs.append(rounded_swap)
        recompute_costs.append(rounded_recompute)

        if swap_ms <= recompute_ms:
            strategies.append("swap")
            total_cost += rounded_swap
        else:
            strategies.append("recompute")
            total_cost += rounded_recompute

    return {
        "strategies": strategies,
        "swap_costs_ms": swap_costs,
        "recompute_costs_ms": recompute_costs,
        "total_cost_ms": round(total_cost, 4),
    }