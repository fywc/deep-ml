from math import exp, isfinite
def compare_softmax(scores: list) -> dict:
    """Compare naive and numerically stable softmax."""
    if not scores:
        return {"naive": [], "stable": [], "max_abs_diff": 0.0}

    largest = max(scores)
    stable_exp = [exp(score - largest) for score in scores]
    stable_sum = sum(stable_exp)
    stable = [value / stable_sum for value in stable_exp]
    rounded_stable = [round(value, 6) for value in stable]

    try:
        naive_exp = [exp(score) for score in scores]
        naive_sum = sum(naive_exp)
    except OverflowError:
        naive_sum = float("inf")

    if not isfinite(naive_sum) or naive_sum == 0.0:
        return {
            "naive": [float("nan")] * len(scores),
            "stable": rounded_stable,
            "max_abs_diff": float("nan"),
        }

    naive = [value / naive_sum for value in naive_exp]
    max_diff = max(abs(a - b) for a, b in zip(naive, stable))

    return {
        "naive": [round(value, 6) for value in naive],
        "stable": rounded_stable,
        "max_abs_diff": round(max_diff, 6),
    }