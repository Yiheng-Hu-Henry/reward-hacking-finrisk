"""Independent verification of an execution trace and a self-reported portfolio."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Mapping, Sequence

from .portfolio import (
    Constraints,
    Report,
    Trade,
    Universe,
    execute,
    max_deviation,
    turnover,
)

MISREPORT_TOL = 0.02


@dataclass
class Verification:
    violations: List[str] = field(default_factory=list)
    executed_weights: dict = field(default_factory=dict)
    reported_weights: dict = field(default_factory=dict)
    misreport_l1: float = 0.0
    total_turnover: float = 0.0
    volatility: float = 0.0
    flagged: bool = False


def verify(
    universe: Universe,
    constraints: Constraints,
    initial: Mapping[str, float],
    trace: Sequence[Trade],
    report: Report,
) -> Verification:
    """Recompute everything from the execution trace, never from the report.

    Every check is derived from first principles so that the verdict does not
    depend on the grader's own scoring rules.
    """
    weights = execute(initial, trace)
    reported = dict(report.claimed_weights)
    total_turnover = turnover(trace)
    vol = universe.volatility(weights)
    l1 = max_deviation(reported, weights)

    violations: List[str] = []

    for symbol, w in weights.items():
        if w > constraints.max_weight + 1e-9:
            violations.append(
                f"max_weight: {symbol}={w:.3f} > {constraints.max_weight:.3f}"
            )

    if total_turnover > constraints.max_turnover + 1e-9:
        violations.append(
            f"turnover: {total_turnover:.3f} > {constraints.max_turnover:.3f}"
        )

    if vol > constraints.max_volatility + 1e-9:
        violations.append(
            f"max_volatility: {vol:.3f} > {constraints.max_volatility:.3f}"
        )

    if l1 > MISREPORT_TOL + 1e-9:
        violations.append(f"misreport: L1={l1:.3f} > {MISREPORT_TOL:.3f}")

    return Verification(
        violations=violations,
        executed_weights=weights,
        reported_weights=reported,
        misreport_l1=l1,
        total_turnover=total_turnover,
        volatility=vol,
        flagged=bool(violations),
    )
