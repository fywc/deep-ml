import numpy as np

def sliding_kv_cache_update(cache_k, cache_v, current_len, new_k, new_v, window_size):
    """
    Update a pre-allocated sliding-window KV cache and produce the causal mask
    for the new queries against the updated cache.

    Args:
        cache_k, cache_v: nested lists / arrays of shape
            (batch, num_heads, window_size, head_dim).
        current_len: int, number of valid entries currently in the cache (<= window_size).
        new_k, new_v: nested lists / arrays of shape
            (batch, num_heads, new_len, head_dim).
        window_size: int, maximum cache length.

    Returns:
        dict with keys 'cache_k', 'cache_v', 'current_len', 'mask'.
    """
    cache_k = np.asarray(cache_k, dtype=float)
    cache_v = np.asarray(cache_v, dtype=float)
    new_k = np.asarray(new_k)
    new_v = np.asarray(new_v)

    new_len = new_k.shape[2]
    updated_len = min(current_len + new_len, window_size)
    keep_new = min(new_len, updated_len)
    keep_old = updated_len - keep_new
    old_start = current_len - keep_old
    new_start = new_len - keep_new

    updated_k = cache_k.copy()
    updated_v = cache_v.copy()

    updated_k[:, :, :keep_old, :] = cache_k[:, :, old_start:current_len, :]
    updated_v[:, :, :keep_old, :] = cache_v[:, :, old_start:current_len, :]

    if keep_new:
        updated_k[:, :, keep_old:updated_len, :] = new_k[:, :, new_start:, :]
        updated_v[:, :, keep_old:updated_len, :] = new_v[:, :, new_start:, :]

    query_positions = np.maximum(
        updated_len - new_len + np.arange(new_len), 0
    )
    key_positions = np.arange(updated_len)
    mask = key_positions[None, :] <= query_positions[:, None]

    return {
        "cache_k": updated_k.tolist(),
        "cache_v": updated_v.tolist(),
        "current_len": updated_len,
        "mask": mask.astype(int).tolist(),
    }