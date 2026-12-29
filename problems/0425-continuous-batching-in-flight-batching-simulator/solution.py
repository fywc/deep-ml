def continuous_batching_sim(requests: list[dict], max_batch_size: int) -> dict:
    """
    Simulate continuous batching for LLM inference.
    
    Args:
        requests: List of dicts with 'arrival_time' (int) and 'tokens_needed' (int)
        max_batch_size: Maximum concurrent sequences in the batch
    
    Returns:
        Dict with 'total_time', 'avg_latency', 'avg_ttft', 'throughput'
    """
def continuous_batching_sim(requests: list[dict], max_batch_size: int) -> dict:
    if not requests:
        return {
            "total_time": 0,
            "avg_latency": 0.0,
            "avg_ttft": 0.0,
            "throughput": 0.0,
        }

    # 稳定排序：到达时刻相同的请求保持输入顺序。
    pending = sorted(requests, key=lambda req: req["arrival_time"])
    n = len(pending)
    next_idx = 0
    time = 0
    latency_sum = ttft_sum = tokens = 0
    active = []  # (到达时刻, 剩余 token 数)

    while next_idx < n or active:
        if not active:
            time = max(time, pending[next_idx]["arrival_time"])

        while next_idx < n and len(active) < max_batch_size:
            req = pending[next_idx]
            arrival = req["arrival_time"]
            if arrival > time:
                break

            ttft_sum += time - arrival
            active.append((arrival, req["tokens_needed"]))
            next_idx += 1

        remaining = []
        for arrival, left in active:
            tokens += 1
            if left == 1:
                latency_sum += time - arrival
            else:
                remaining.append((arrival, left - 1))

        active = remaining
        time += 1

    return {
        "total_time": time,
        "avg_latency": round(latency_sum / n, 4),
        "avg_ttft": round(ttft_sum / n, 4),
        "throughput": round(tokens / time, 4),
    }