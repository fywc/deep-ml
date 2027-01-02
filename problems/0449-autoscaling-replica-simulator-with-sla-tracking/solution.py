def autoscale_simulate(rps_series: list, capacity_per_replica: int, min_replicas: int, max_replicas: int, scale_up_threshold: float, scale_down_threshold: float, cooldown_steps: int) -> dict:
    """
    Simulate autoscaling of model-serving replicas with SLA tracking.

    Args:
        rps_series: List of requests per second at each time step
        capacity_per_replica: Max RPS each replica can handle
        min_replicas: Minimum number of replicas
        max_replicas: Maximum number of replicas
        scale_up_threshold: Utilization threshold to trigger scale-up
        scale_down_threshold: Utilization threshold to trigger scale-down
        cooldown_steps: Steps to wait after a scaling action before scaling again

    Returns:
        Dict with simulation results
    """
    replicas = peak_replicas = min_replicas
    cooldown = 0
    violations = dropped_requests = 0
    utilization_sum = 0.0

    for rps in rps_series:
        capacity = replicas * capacity_per_replica
        utilization = rps / capacity
        utilization_sum += utilization

        if rps > capacity:
            violations += 1
            dropped_requests += rps - capacity

        if cooldown > 0:
            cooldown -= 1
            continue

        if utilization > scale_up_threshold and replicas < max_replicas:
            replicas += 1
        elif utilization < scale_down_threshold and replicas > min_replicas:
            replicas -= 1
        else:
            continue

        peak_replicas = max(peak_replicas, replicas)
        cooldown = cooldown_steps

    average = utilization_sum / len(rps_series) if rps_series else 0.0
    return {
        "final_replicas": replicas,
        "total_sla_violations": violations,
        "average_utilization": round(average, 2),
        "max_replicas_used": peak_replicas,
        "total_dropped_requests": dropped_requests,
    }