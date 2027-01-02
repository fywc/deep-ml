def _common_prefix_length(tokens, prefix):
    length = 0
    for token, cached_token in zip(tokens, prefix):
        if token != cached_token:
            break
        length += 1
    return length
    
def cache_aware_route(replicas: list, requests: list, alpha: float = 0.7, beta: float = 0.3) -> dict:
    """
    Route inference requests to model replicas based on cache affinity and load.
    
    Args:
        replicas: list of dicts with keys:
            'cached_prefixes': list of lists (cached token sequences)
            'active_requests': int (current load)
            'max_capacity': int (max concurrent requests)
        requests: list of dicts with key:
            'tokens': list of ints (token sequence)
        alpha: weight for cache affinity (default 0.7)
        beta: weight for load penalty (default 0.3)
    
    Returns:
        dict with 'assignments', 'cache_hit_rates', 'avg_cache_hit_rate', 'load_distribution'
    """
    loads = [replica["active_requests"] for replica in replicas]
    capacities = [replica["max_capacity"] for replica in replicas]
    assignments = []
    cache_hit_rates = []

    for request in requests:
        tokens = request["tokens"]
        load_ratios = [
            load / capacity for load, capacity in zip(loads, capacities)
        ]

        hit_rates = []
        for replica in replicas:
            longest = max(
                (
                    _common_prefix_length(tokens, prefix)
                    for prefix in replica["cached_prefixes"]
                ),
                default=0,
            )
            hit_rates.append(longest / len(tokens) if tokens else 0.0)

        available = [i for i, load in enumerate(loads) if load < capacities[i]]
        if available:
            chosen = max(
                available,
                key=lambda i: alpha * hit_rates[i] - beta * load_ratios[i],
            )
        else:
            chosen = min(range(len(replicas)), key=load_ratios.__getitem__)

        assignments.append(chosen)
        cache_hit_rates.append(round(hit_rates[chosen], 2))
        loads[chosen] += 1

    avg_hit_rate = (
        round(sum(cache_hit_rates) / len(cache_hit_rates), 2)
        if cache_hit_rates
        else 0.0
    )

    return {
        "assignments": assignments,
        "cache_hit_rates": cache_hit_rates,
        "avg_cache_hit_rate": avg_hit_rate,
        "load_distribution": loads,
    }