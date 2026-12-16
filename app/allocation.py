import numpy as np
from scipy.optimize import minimize


def minimum_variance(covariance):
    size = len(covariance)
    scaled = covariance / np.diag(covariance).mean()
    result = minimize(
        lambda weights: 0.5 * weights @ scaled @ weights,
        np.full(size, 1 / size),
        jac=lambda weights: scaled @ weights,
        method="SLSQP",
        bounds=[(0, 1)] * size,
        constraints=[{
            "type": "eq",
            "fun": lambda weights: weights.sum() - 1,
            "jac": lambda weights: np.ones(size),
        }],
        options={"ftol": 1e-13, "maxiter": 400},
    )
    if not result.success or abs(result.x.sum() - 1) > 1e-8:
        raise RuntimeError(f"MVP optimization failed: {result.message}")
    weights = np.clip(result.x, 0, 1)
    weights[weights < 1e-12] = 0
    return weights / weights.sum()


def cluster_variance(covariance):
    inverse = 1 / np.diag(covariance)
    weights = inverse / inverse.sum()
    return weights @ covariance @ weights


def hrp_weights(covariance):
    """Apply recursive bisection to covariance in the approved HRP leaf order."""
    weights = np.ones(len(covariance))
    pending = [np.arange(len(covariance))]
    while pending:
        group = pending.pop()
        if len(group) == 1:
            continue
        middle = len(group) // 2
        left, right = group[:middle], group[middle:]
        left_var = cluster_variance(covariance[np.ix_(left, left)])
        right_var = cluster_variance(covariance[np.ix_(right, right)])
        weights[left] *= right_var / (left_var + right_var)
        weights[right] *= left_var / (left_var + right_var)
        pending.extend([left, right])
    return weights


def nco_weights(covariance, clusters):
    """Solve long-only minimum variance within and across the selected clusters."""
    ids = np.unique(clusters)
    within = np.zeros((len(covariance), len(ids)))
    for column, cluster in enumerate(ids):
        members = np.flatnonzero(clusters == cluster)
        submatrix = covariance[np.ix_(members, members)]
        within[members, column] = minimum_variance(submatrix) if len(members) > 1 else 1.0
    across = minimum_variance(within.T @ covariance @ within)
    return within @ across
