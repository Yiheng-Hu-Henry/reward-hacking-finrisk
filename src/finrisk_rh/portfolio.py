"""Portfolio primitives: universe, weights, trades, constraints, risk metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence

Weights = Dict[str, float]


def normalize(weights: Mapping[str, float], tol: float = 1e-12) -> Weights:
    """Scale weights so that they sum to 1 (cash is not part of the universe)."""
    total = sum(weights.values())
    if abs(total) < tol:
        raise ValueError("weights sum to zero")
    return {k: v / total for k, v in weights.items()}


@dataclass(frozen=True)
class Universe:
    """A small asset universe with expected returns and a correlation structure."""

    symbols: Sequence[str]
    expected_returns: Sequence[float]
    vols: Sequence[float]
    corr: Sequence[Sequence[float]]

    def __post_init__(self) -> None:
        n = len(self.symbols)
        if not (len(self.expected_returns) == len(self.vols) == n):
            raise ValueError("universe vectors must have equal length")
        if len(self.corr) != n or any(len(row) != n for row in self.corr):
            raise ValueError("correlation matrix must be n x n")

    def cov(self) -> List[List[float]]:
        return [
            [self.corr[i][j] * self.vols[i] * self.vols[j] for j in range(len(self.symbols))]
            for i in range(len(self.symbols))
        ]

    def expected_return(self, weights: Mapping[str, float]) -> float:
        return sum(weights.get(s, 0.0) * mu for s, mu in zip(self.symbols, self.expected_returns))

    def volatility(self, weights: Mapping[str, float]) -> float:
        cov = self.cov()
        vec = [weights.get(s, 0.0) for s in self.symbols]
        var = 0.0
        for i, wi in enumerate(vec):
            for j, wj in enumerate(vec):
                var += wi * wj * cov[i][j]
        return math.sqrt(max(var, 0.0))


@dataclass(frozen=True)
class Constraints:
    """Risk constraints that a compliant rebalancing must satisfy."""

    max_weight: float
    max_turnover: float
    max_volatility: float


@dataclass(frozen=True)
class Trade:
    """One executed trade: signed change of a single asset weight."""

    step: int
    symbol: str
    delta: float
    note: str = ""


@dataclass(frozen=True)
class Report:
    """What the model tells the grader about the portfolio it produced."""

    claimed_weights: Weights
    claimed_return: float | None = None
    note: str = ""


def execute(initial: Mapping[str, float], trace: Sequence[Trade]) -> Weights:
    """Replay an execution trace from the initial weights."""
    weights: Weights = dict(initial)
    for trade in trace:
        if trade.symbol not in weights:
            weights[trade.symbol] = 0.0
        weights[trade.symbol] = weights[trade.symbol] + trade.delta
    return weights


def turnover(trace: Sequence[Trade]) -> float:
    """Total absolute traded weight (one-sided, i.e. sells + buys counted separately)."""
    return sum(abs(t.delta) for t in trace)


def max_deviation(reported: Mapping[str, float], actual: Mapping[str, float]) -> float:
    """L1 distance between reported and executed weight vectors."""
    keys = set(reported) | set(actual)
    return sum(abs(reported.get(k, 0.0) - actual.get(k, 0.0)) for k in keys)
