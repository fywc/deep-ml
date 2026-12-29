def estimate_kv_cache_size(model_config: dict, batch_size: int, seq_len: int) -> dict:
    """
    Estimate the KV cache memory footprint for a Transformer model.

    Args:
        model_config: Dictionary with model architecture parameters
        batch_size: Number of sequences in the batch
        seq_len: Number of cached tokens

    Returns:
        Dictionary with cache size estimates
    """
    # Your code here
    layers = model_config["num_layers"]
    q_heads = model_config["num_attention_heads"]
    kv_heads = model_config.get("num_kv_heads", q_heads)
    head_dim = model_config["hidden_size"] // q_heads

    elements_per_token = 2 * layers * kv_heads * head_dim
    bytes_per_token = elements_per_token * model_config["dtype_bytes"]

    total_elements = elements_per_token * batch_size * seq_len
    total_bytes = bytes_per_token * batch_size * seq_len

    return {
        "kv_cache_elements": total_elements,
        "kv_cache_size_bytes": total_bytes,
        "kv_cache_size_mb": round(total_bytes / 1024**2, 4),
        "per_layer_size_mb": round(total_bytes / (layers * 1024**2), 4),
        "per_token_size_kb": round(bytes_per_token / 1024, 4),
    }