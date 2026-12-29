# Cell 1
def compare_batching(requests: list, max_batch_size: int, time_per_step: float) -> dict:
    """
    Simulate and compare static vs continuous batching strategies for LLM serving.
    
    Args:
        requests: List of integers, each representing decode steps for a request
        max_batch_size: Maximum concurrent requests the GPU can handle
        time_per_step: Time in milliseconds for one decode step
    
    Returns:
        Dictionary with performance metrics for both strategies
    """
    # Your code here
    from heapq import heapify, heapreplace
    static_steps = sum(
        max(requests[i:i + max_batch_size])
        for i in range(0, len(requests), max_batch_size)
    )
    end_times = requests[:max_batch_size]
    heapify(end_times)
    for length in requests[max_batch_size:]:
        heapreplace(end_times, end_times[0] + length)
    continuous_steps = max(end_times, default=0)

    n = len(requests)
    tokens = sum(requests)
    static_ms = static_steps * time_per_step
    continuous_ms = continuous_steps * time_per_step

    result = {
        "static_total_time": static_ms,
        "continuous_total_time": continuous_ms,
        "static_throughput": 1000 * n / static_ms if n else 0.0,
        "continuous_throughput": 1000 * n / continuous_ms if n else 0.0,
        "static_gpu_utilization": tokens / (static_steps * max_batch_size) if n else 0.0,
        "continuous_gpu_utilization": tokens / (continuous_steps * max_batch_size) if n else 0.0,
        "speedup": static_steps / continuous_steps if n else 0.0,
    }
    return {key: round(value, 4) for key, value in result.items()}