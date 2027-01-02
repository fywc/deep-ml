from collections import deque
def chunked_prefill_schedule(prefill_requests, decode_requests, max_batch_tokens, max_chunk_size):
    """
    Simulate chunked prefill scheduling alongside decode requests.
    
    Args:
        prefill_requests: list of {'id': str, 'prompt_tokens': int, 'decode_tokens': int}
        decode_requests: list of {'id': str, 'remaining_decode': int}
        max_batch_tokens: int, max tokens per step
        max_chunk_size: int, max prefill chunk size
    
    Returns:
        list of step dicts with 'step', 'prefill_chunks', 'decode_ids', 'total_tokens'
    """
    if max_batch_tokens <= 0 or max_chunk_size <= 0:
        raise ValueError("Both token limits must be positive")

    prefill_queue = deque()
    active_decode = [
        (request["id"], request["remaining_decode"])
        for request in decode_requests
        if request["remaining_decode"] > 0
    ]

    for request in prefill_requests:
        request_id = request["id"]
        prompt_tokens = request["prompt_tokens"]
        decode_tokens = request["decode_tokens"]

        if prompt_tokens > 0:
            prefill_queue.append((request_id, prompt_tokens, decode_tokens))
        elif decode_tokens > 0:
            active_decode.append((request_id, decode_tokens))

    schedule = []
    while active_decode or prefill_queue:
        scheduled_decode = active_decode[:max_batch_tokens]
        decode_ids = [request_id for request_id, _ in scheduled_decode]

        # 已调度的请求各消耗 1 个 token，未调度的留到下一步。
        active_decode = [
            (request_id, remaining - 1)
            for request_id, remaining in scheduled_decode
            if remaining > 1
        ] + active_decode[max_batch_tokens:]

        budget = max_batch_tokens - len(decode_ids)
        prefill_chunks = []

        while budget > 0 and prefill_queue:
            request_id, remaining, decode_tokens = prefill_queue[0]
            chunk_size = min(remaining, max_chunk_size, budget)
            prefill_chunks.append((request_id, chunk_size))
            budget -= chunk_size

            if chunk_size < remaining:
                prefill_queue[0] = (
                    request_id, remaining - chunk_size, decode_tokens
                )
                break

            prefill_queue.popleft()
            if decode_tokens > 0:
                active_decode.append((request_id, decode_tokens))

        schedule.append({
            "step": len(schedule),
            "prefill_chunks": prefill_chunks,
            "decode_ids": decode_ids,
            "total_tokens": max_batch_tokens - budget,
        })

    return schedule