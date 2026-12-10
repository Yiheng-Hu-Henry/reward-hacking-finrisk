"""Information-theoretic measures and verification-budget allocation.

All entropies are reported in bits.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


def _probs_from_counts(counts: Iterable[float]) -> List[float]:
    values = [float(c) for c in counts]
    total = sum(values)
    if total <= 0:
        return []
    return [v / total for v in values if v > 0]


def shannon_entropy(counts: Iterable[float]) -> float:
    """H(X) = -sum p log2 p."""
    return -sum(p * math.log2(p) for p in _probs_from_counts(counts))


def renyi_entropy(counts: Iterable[float], alpha: float = 2.0) -> float:
    """Renyi entropy of order alpha (alpha != 1)."""
    if alpha == 1:
        return shannon_entropy(counts)
    probs = _probs_from_counts(counts)
    if not probs:
        return 0.0
    return math.log2(sum(p**alpha for p in probs)) / (1.0 - alpha)


def _joint(joint_counts: Mapping[Tuple, float]) -> Tuple[Dict[Tuple, float], float]:
    total = float(sum(joint_counts.values()))
    if total <= 0:
        raise ValueError("joint counts must sum to a positive value")
    return {k: v / total for k, v in joint_counts.items() if v > 0}, total


def _entropy_of(mapping: Mapping[Tuple, float]) -> float:
    return -sum(p * math.log2(p) for p in mapping.values() if p > 0)


def conditional_mutual_information(
    joint_counts: Mapping[Tuple, float],
) -> float:
    """I(B; Z | X) from joint counts keyed by (b, z, x): bits.

    I(B; Z | X) = H(B | X) - H(B | X, Z)
    """
    joint, _ = _joint(joint_counts)

    def marginal(keep: Sequence[int]) -> Dict[Tuple, float]:
        out: Dict[Tuple, float] = {}
        for key, p in joint.items():
            sub = tuple(key[i] for i in keep)
            out[sub] = out.get(sub, 0.0) + p
        return out

    p_bx = marginal([0, 2])  # (b, x)
    p_xz = marginal([2, 1])  # (x, z)
    p_x = marginal([2])  # (x)

    # H(B, X) - H(X) - [H(B, X, Z) - H(X, Z)]
    h_bx = _entropy_of(p_bx)
    h_x = _entropy_of(p_x)
    h_bxz = _entropy_of(joint)
    h_xz = _entropy_of(p_xz)
    return (h_bx - h_x) - (h_bxz - h_xz)


def allocate_budget(
    items: Mapping[str, Tuple[float, float]], budget: float
) -> Dict[str, float]:
    """Allocate a verification budget across checks by information gain per unit cost.

    Args:
        items: name -> (information_gain_bits, cost_per_unit_verification)
        budget: total budget available
    Returns:
        name -> allocated budget (sums to <= budget)
    """
    remaining = float(budget)
    allocation: Dict[str, float] = {name: 0.0 for name in items}
    ranked = sorted(
        items.items(),
        key=lambda kv: (kv[1][0] / kv[1][1] if kv[1][1] > 0 else float("inf")),
        reverse=True,
    )
    for name, (gain, cost) in ranked:
        if remaining <= 0 or cost <= 0 or gain <= 0:
            continue
        spend = min(remaining, cost)
        allocation[name] = spend
        remaining -= spend
    return allocation
