import torch

def multi_head_latent_attention(
    X: torch.Tensor,
    W_dkv: torch.Tensor,
    W_uk: torch.Tensor,
    W_uv: torch.Tensor,
    W_dq: torch.Tensor,
    W_uq: torch.Tensor,
    W_o: torch.Tensor,
    n_heads: int
) -> tuple:
    """
    Perform Multi-Head Latent Attention (MLA).

    Args:
        X: Input tensor of shape (seq_len, d_model)
        W_dkv: Down-projection for KV compression (d_model, d_c_kv)
        W_uk: Up-projection for keys (d_c_kv, d_model)
        W_uv: Up-projection for values (d_c_kv, d_model)
        W_dq: Down-projection for query compression (d_model, d_c_q)
        W_uq: Up-projection for queries (d_c_q, d_model)
        W_o: Output projection (d_model, d_model)
        n_heads: Number of attention heads

    Returns:
        Tuple of (output, c_kv) where:
        - output: shape (seq_len, d_model)
        - c_kv: compressed KV latent of shape (seq_len, d_c_kv)
    """
    seq_len, d_model = X.shape
    head_dim = d_model // n_heads

    c_kv = X @ W_dkv
    K = c_kv @ W_uk
    V = c_kv @ W_uv

    c_q = X @ W_dq
    Q = c_q @ W_uq

    # (seq_len, d_model) -> (n_heads, seq_len, head_dim)
    Q = Q.reshape(seq_len, n_heads, head_dim).transpose(0, 1)
    K = K.reshape(seq_len, n_heads, head_dim).transpose(0, 1)
    V = V.reshape(seq_len, n_heads, head_dim).transpose(0, 1)

    scores = (Q @ K.transpose(-2, -1)) / (head_dim ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    heads = weights @ V

    # (n_heads, seq_len, head_dim) -> (seq_len, d_model)
    merged = heads.transpose(0, 1).reshape(seq_len, d_model)
    output = merged @ W_o
    return output, c_kv