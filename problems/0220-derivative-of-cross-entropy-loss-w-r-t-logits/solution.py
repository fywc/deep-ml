def cross_entropy_derivative(logits: list[float], target: int) -> list[float]:
    """
    Compute the derivative of cross-entropy loss with respect to logits.
    
    Args:
        logits: Raw model outputs (before softmax)
        target: Index of the true class (0-indexed)
        
    Returns:
        Gradient vector where gradient[i] = dL/d(logits[i])
    """
    from math import exp
    max_logit = max(logits)
    exp_logits = [exp(logit - max_logit) for logit in logits]
    denominator = sum(exp_logits)

    gradient = [value / denominator for value in exp_logits]
    gradient[target] -= 1.0
    return gradient