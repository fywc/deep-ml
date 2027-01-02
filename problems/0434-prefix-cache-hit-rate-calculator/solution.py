import torch

def prefix_cache_hit_rate(prompts: list, cache: list) -> dict:
    """
    Calculate the prefix cache hit rate for a batch of tokenized prompts using PyTorch.

    Args:
        prompts: List of tokenized prompts (list of list of ints).
        cache: List of cached prefixes (list of list of ints).

    Returns:
        Dictionary with 'hit_rate', 'cached_tokens', and 'total_tokens'.
    """
    # Convert prompts and cache entries to torch.Tensors
    # Use torch.equal() to compare tensor slices for prefix matching
    # Your code here
    total_tokens = 0
    cached_tokens = 0

    for prompt in prompts:
        total_tokens += len(prompt)
        longest = 0

        for prefix in cache:
            length = len(prefix)
            if longest < length <= len(prompt) and prompt[:length] == prefix:
                longest = length

        cached_tokens += longest

    return {
        "hit_rate": round(cached_tokens / total_tokens, 4) if total_tokens else 0.0,
        "cached_tokens": cached_tokens,
        "total_tokens": total_tokens,
    }