# Cell 1
import torch

def calculate_latency_percentiles(latencies: torch.Tensor) -> dict[str, float]:
    """
    Calculate P50, P95, and P99 latency percentiles.
    
    Args:
        latencies: Tensor of latency measurements
    
    Returns:
        Dictionary with keys 'P50', 'P95', 'P99' containing
        the respective percentile values rounded to 4 decimal places
    """
    # Your code here
    values = sorted(latencies.tolist())
    keys = ("P50", "P95", "P99")

    if not values:
        return dict.fromkeys(keys, 0.0)

    def percentile(q):
        pos = q * (len(values) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(values) - 1)
        value = values[lo] + (pos - lo) * (values[hi] - values[lo])
        return round(float(value), 4)

    return {key: percentile(q) for key, q in zip(keys, (0.50, 0.95, 0.99))}