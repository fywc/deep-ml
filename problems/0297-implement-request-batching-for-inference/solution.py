def batch_requests(requests: list, max_batch_size: int, max_wait_time: float) -> list:
    """
    Group inference requests into batches based on size and time constraints.
    
    Args:
        requests: List of dicts with 'id', 'timestamp', 'features'
        max_batch_size: Maximum number of requests per batch
        max_wait_time: Maximum time to wait before processing a batch
    
    Returns:
        List of tuples: (request_ids, batched_features, process_time)
    """
    # Your code here
    batches = []
    ids = []
    features = []
    start_time = last_time = 0.0

    for request in sorted(requests, key=lambda item: item["timestamp"]):
        timestamp = request["timestamp"]

        if ids and (
            len(ids) == max_batch_size
            or timestamp - start_time > max_wait_time
        ):
            batches.append((ids, features, round(last_time, 4)))
            ids = []
            features = []

        if not ids:
            start_time = timestamp

        ids.append(request["id"])
        features.append(request["features"])
        last_time = timestamp

    if ids:
        batches.append((ids, features, round(last_time, 4)))

    return batches