import numpy as np

def manual_cross_entropy_backward(logits: np.ndarray, y: np.ndarray) -> dict:
    """
    Manually compute gradients through every intermediate of softmax + NLL loss.

    Args:
        logits: numpy array of shape (n, C)
        y:      numpy array of integer class indices, shape (n,)

    Returns:
        Dictionary with keys 'dlogprobs', 'dprobs', 'dcounts_sum_inv',
        'dcounts_sum', 'dcounts', 'dnorm_logits', 'dlogit_maxes', 'dlogits'.
    """
    logits = np.asarray(logits, dtype=np.float64)
    n = logits.shape[0]
    rows = np.arange(n)

    logit_maxes = logits.max(axis=1, keepdims=True)
    norm_logits = logits - logit_maxes
    counts = np.exp(norm_logits)
    counts_sum = counts.sum(axis=1, keepdims=True)
    counts_sum_inv = 1.0 / counts_sum
    probs = counts * counts_sum_inv

    dlogprobs = np.zeros_like(probs)
    dlogprobs[rows, y] = -1.0 / n

    dprobs = np.zeros_like(probs)
    dprobs[rows, y] = dlogprobs[rows, y] / probs[rows, y]

    dcounts_sum_inv = (dprobs * counts).sum(axis=1, keepdims=True)
    dcounts_sum = -dcounts_sum_inv / counts_sum**2
    dcounts = dprobs * counts_sum_inv + dcounts_sum

    dnorm_logits = dcounts * counts
    dlogit_maxes = -dnorm_logits.sum(axis=1, keepdims=True)

    dlogits = dnorm_logits.copy()
    dlogits[rows, logits.argmax(axis=1)] += dlogit_maxes[:, 0]

    return {
        "dlogprobs": dlogprobs,
        "dprobs": dprobs,
        "dcounts_sum_inv": dcounts_sum_inv,
        "dcounts_sum": dcounts_sum,
        "dcounts": dcounts,
        "dnorm_logits": dnorm_logits,
        "dlogit_maxes": dlogit_maxes,
        "dlogits": dlogits,
    }
