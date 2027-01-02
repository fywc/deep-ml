def analyze_memory_fragmentation(block_status: list) -> dict:
    """
    Analyze memory fragmentation in a block-based memory pool.

    Args:
        block_status: List of ints where 1 = allocated block, 0 = free block

    Returns:
        dict with keys:
            'utilization': float, fraction of allocated blocks
            'num_free_fragments': int, count of contiguous free regions
            'largest_free_fragment': int, size of largest contiguous free region
            'fragmentation_ratio': float, measure of free memory scatter
    """
    total = len(block_status)
    total_free = 0
    num_free_fragments = 0
    current_run = 0
    largest_free_fragment = 0

    for status in block_status:
        if status == 1:
            current_run = 0
            continue

        if current_run == 0:
            num_free_fragments += 1

        current_run += 1
        total_free += 1
        largest_free_fragment = max(largest_free_fragment, current_run)

    utilization = (total - total_free) / total if total else 0.0
    fragmentation_ratio = (
        1.0 - largest_free_fragment / total_free if total_free else 0.0
    )

    return {
        "utilization": round(utilization, 4),
        "num_free_fragments": num_free_fragments,
        "largest_free_fragment": largest_free_fragment,
        "fragmentation_ratio": round(fragmentation_ratio, 4),
    }