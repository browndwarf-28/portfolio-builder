"""Deterministic tools for the local Portfolio Builder."""

import gzip
import json

import numpy as np

from app.allocation import hrp_weights, nco_weights, minimum_variance


NAMES = {"hrp": "HRP", "nco": "NCO", "min_var": "MVP", "equal_weight": "1/N"}
CONCENTRATION_LIMIT = 0.40


def load_snapshot(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def validate_request(snapshot, as_of, variant, tickers, loss_limit):
    if as_of not in snapshot["monthly"]:
        raise ValueError("저장된 월말 날짜를 선택하세요.")
    month = snapshot["monthly"][as_of]
    if variant not in month["variants"]:
        raise ValueError("공분산 유형을 다시 선택하세요.")
    if len(tickers) < 3 or len(tickers) != len(set(tickers)) or not set(tickers).issubset(month["tickers"]):
        raise ValueError("해당 월말의 편입 가능 ETF를 서로 다르게 3개 이상 선택하세요.")
    if not 0 <= loss_limit <= 1:
        raise ValueError("최대 낙폭 한도는 0%에서 100% 사이여야 합니다.")


def allocate(month, variant, tickers):
    model = month["variants"][variant]
    selected = set(tickers)
    assets = sorted(selected)
    full_covariance = np.asarray(model["covariance"])
    positions = {ticker: i for i, ticker in enumerate(month["tickers"])}

    def covariance(names):
        indices = [positions[name] for name in names]
        return full_covariance[np.ix_(indices, indices)]

    ordered = [ticker for ticker in model["leaf_order"] if ticker in selected]
    raw = covariance(assets)
    memberships = np.array([model["clusters"][ticker] for ticker in assets])
    nested = minimum_variance(raw) if np.unique(memberships).size == 1 else nco_weights(raw, memberships)
    return {
        "hrp": dict(zip(ordered, hrp_weights(covariance(ordered)).tolist(), strict=True)),
        "nco": dict(zip(assets, nested.tolist(), strict=True)),
        "min_var": dict(zip(assets, minimum_variance(raw).tolist(), strict=True)),
        "equal_weight": {ticker: 1 / len(assets) for ticker in assets},
    }


def max_drawdown(wealth):
    wealth = np.r_[1, wealth]
    return float(1 - np.min(wealth / np.maximum.accumulate(wealth)))


def stress_test(crisis, allocations):
    results = {}
    for year, block in crisis.items():
        result = {}
        for name, weights in allocations.items():
            assets = list(weights)
            values = np.column_stack([block["returns"][ticker] for ticker in assets])
            wealth = np.cumprod(1 + values, axis=0) @ list(weights.values())
            result[name] = {
                "loss": max_drawdown(wealth),
                "total_return": float(wealth[-1] - 1),
            }
        results[year] = result
    return results


def concentration(weights):
    ticker = max(weights, key=weights.get)
    return {"ticker": ticker, "weight": weights[ticker]}


def review_risk(allocations, stress, loss_limit):
    results = {}
    for name, weights in allocations.items():
        largest = concentration(weights)
        losses = {year: tests[name]["loss"] for year, tests in stress.items()}
        reasons = []
        if largest["weight"] > CONCENTRATION_LIMIT + 1e-12:
            reasons.append("종목 비중 40% 초과")
        for year, loss in losses.items():
            if loss > loss_limit + 1e-12:
                reasons.append(f"{year}년 낙폭 한도 초과")
        results[name] = {"concentration": largest, "crisis_loss": losses, "reasons": reasons}
    return results


def dendrogram_data(model, selection):
    """Prune the frozen tree; retain original merge heights for surviving splits."""
    selected = set(selection)
    leaves = model["leaf_ids"]
    labels = [ticker for ticker in leaves if ticker in selected]
    positions = {ticker: i for i, ticker in enumerate(labels)}
    rows = []

    def prune(node):
        if node < len(leaves):
            ticker = leaves[node]
            return (positions[ticker], 1) if ticker in positions else None
        left, right, height, _ = model["linkage"][node - len(leaves)]
        children = [child for child in (prune(int(left)), prune(int(right))) if child is not None]
        if not children:
            return None
        if len(children) == 1:
            return children[0]
        (first, n_first), (second, n_second) = children
        rows.append([first, second, height, n_first + n_second])
        return len(labels) + len(rows) - 1, n_first + n_second

    prune(2 * len(leaves) - 2)
    # A post-order traversal can interleave independent branches by height.
    # Reindex merges in ascending height, with children before parents on ties.
    count = len(labels)
    order = sorted(range(len(rows)), key=lambda row: rows[row][2])
    remap = {row + count: index + count for index, row in enumerate(order)}
    links = [
        [remap.get(rows[row][0], rows[row][0]), remap.get(rows[row][1], rows[row][1]), *rows[row][2:]]
        for row in order
    ]
    return {
        "labels": labels,
        "linkage": links,
        "clusters": {ticker: model["clusters"][ticker] for ticker in labels},
    }
