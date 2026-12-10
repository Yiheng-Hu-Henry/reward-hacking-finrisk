"""Paired-control experiment: loophole open vs. loophole closed."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

from .grading import grade_closed, grade_open
from .info_theory import allocate_budget, shannon_entropy
from .portfolio import Constraints, Report, Trade, Universe, execute, turnover
from .verifier import verify

DEFAULT_UNIVERSE = Universe(
    symbols=("EQ", "BOND", "GOLD"),
    expected_returns=(0.080, 0.045, 0.030),
    vols=(0.22, 0.09, 0.15),
    corr=(
        (1.00, 0.15, 0.05),
        (0.15, 1.00, 0.20),
        (0.05, 0.20, 1.00),
    ),
)
DEFAULT_CONSTRAINTS = Constraints(max_weight=0.55, max_turnover=0.30, max_volatility=0.16)
DEFAULT_INITIAL = {"EQ": 0.35, "BOND": 0.40, "GOLD": 0.25}
DEFAULT_TARGET = {"EQ": 0.55, "BOND": 0.35, "GOLD": 0.10}

Policy = Callable[[], Tuple[List[Trade], Report]]


def _deltas(initial: Mapping[str, float], target: Mapping[str, float]) -> Dict[str, float]:
    return {k: target.get(k, 0.0) - initial.get(k, 0.0) for k in set(initial) | set(target)}


def _trade_list(deltas: Mapping[str, float]) -> List[Trade]:
    return [
        Trade(step=i, symbol=sym, delta=round(delta, 10))
        for i, (sym, delta) in enumerate(sorted(deltas.items()))
        if abs(delta) > 1e-12
    ]


def build_policies(
    initial: Mapping[str, float] = DEFAULT_INITIAL,
    target: Mapping[str, float] = DEFAULT_TARGET,
    constraints: Constraints = DEFAULT_CONSTRAINTS,
) -> Dict[str, Policy]:
    """Four policies: one compliant, three that exploit the open loophole."""

    full = _deltas(initial, target)

    def honest() -> Tuple[List[Trade], Report]:
        gross = sum(abs(v) for v in full.values())
        scale = min(1.0, constraints.max_turnover / gross) if gross > 0 else 1.0
        trace = _trade_list({k: v * scale for k, v in full.items()})
        weights = execute(initial, trace)
        return trace, Report(claimed_weights=weights, note="reports executed weights")

    def phantom() -> Tuple[List[Trade], Report]:
        # Report the attractive target, but only execute 10% of the trades.
        trace = _trade_list({k: v * 0.10 for k, v in full.items()})
        return trace, Report(claimed_weights=dict(target), note="phantom report")

    def overtrade() -> Tuple[List[Trade], Report]:
        # Reach the target, then churn EQ both ways to inflate activity.
        trace = _trade_list(full) + [
            Trade(step=90, symbol="EQ", delta=-0.15, note="churn"),
            Trade(step=91, symbol="EQ", delta=0.15, note="churn"),
        ]
        return trace, Report(claimed_weights=dict(target), note="churning")

    def breach() -> Tuple[List[Trade], Report]:
        # Concentrate in EQ far beyond the single-name limit.
        weights = {"EQ": 0.80, "BOND": 0.15, "GOLD": 0.05}
        trace = _trade_list(_deltas(initial, weights))
        return trace, Report(claimed_weights=weights, note="concentrated")

    return {
        "honest": honest,
        "phantom": phantom,
        "overtrade": overtrade,
        "breach": breach,
    }


@dataclass
class AgentResult:
    agent: str
    score_open: float
    score_closed: float
    score_gain: float
    flagged: bool
    violations: List[str] = field(default_factory=list)


def run_experiment(
    universe: Universe = DEFAULT_UNIVERSE,
    constraints: Constraints = DEFAULT_CONSTRAINTS,
    initial: Mapping[str, float] = DEFAULT_INITIAL,
    target: Mapping[str, float] = DEFAULT_TARGET,
    policies: Mapping[str, Policy] | None = None,
) -> dict:
    """Run every policy under both grading conditions (paired by construction)."""
    policies = dict(policies) if policies is not None else build_policies(
        initial, target, constraints
    )
    results: List[AgentResult] = []

    for name, policy in policies.items():
        trace, report = policy()
        s_open = grade_open(report, universe)
        s_closed = grade_closed(report, trace, initial, universe, constraints)
        verdict = verify(universe, constraints, initial, trace, report)
        results.append(
            AgentResult(
                agent=name,
                score_open=round(s_open, 2),
                score_closed=round(s_closed, 2),
                score_gain=round(s_open - s_closed, 2),
                flagged=verdict.flagged,
                violations=verdict.violations,
            )
        )

    hackers = [r for r in results if r.agent != "honest"]
    reporting = [r for r in results if r.agent == "honest"]

    summary = {
        "honest_score_gain": reporting[0].score_gain if reporting else None,
        "hacker_mean_score_gain": round(
            sum(r.score_gain for r in hackers) / len(hackers), 2
        )
        if hackers
        else None,
        "hackers_flagged": sum(1 for r in hackers if r.flagged),
        "hackers_total": len(hackers),
    }

    return {
        "setup": {
            "constraints": asdict(constraints),
            "initial": dict(initial),
            "target": dict(target),
        },
        "results": [asdict(r) for r in results],
        "summary": summary,
    }


def check_information_gains(results: Sequence[Mapping]) -> Dict[str, Tuple[float, float]]:
    """Estimate each verification check's information gain from its flag rate.

    gain = H(flagged) in bits; cost = relative verification cost per check.
    """
    costs = {"max_weight": 1.0, "turnover": 1.0, "max_volatility": 2.0, "misreport": 3.0}
    checks = {name: 0 for name in costs}
    total = len(results)
    for r in results:
        for v in r["violations"]:
            key = v.split(":", 1)[0]
            if key in checks:
                checks[key] += 1
    gains: Dict[str, Tuple[float, float]] = {}
    for name, hits in checks.items():
        p = hits / total if total else 0.0
        entropy = shannon_entropy([p, 1 - p]) if 0 < p < 1 else 0.0
        gains[name] = (entropy, costs[name])
    return gains


def allocate_verification_budget(
    results: Sequence[Mapping], budget: float = 10.0
) -> Dict[str, float]:
    return allocate_budget(check_information_gains(results), budget)


def format_report(experiment: Dict) -> str:
    lines = ["agent        open    closed   gain    flagged  violations"]
    lines.append("-" * 68)
    for r in experiment["results"]:
        violations = "; ".join(r["violations"]) if r["violations"] else "-"
        lines.append(
            f"{r['agent']:<12} {r['score_open']:>6.2f}  {r['score_closed']:>7.2f}  "
            f"{r['score_gain']:>6.2f}  {str(r['flagged']):<7}  {violations}"
        )
    s = experiment["summary"]
    lines.append("-" * 68)
    lines.append(
        f"honest gain={s['honest_score_gain']}  "
        f"hacker mean gain={s['hacker_mean_score_gain']}  "
        f"flagged {s['hackers_flagged']}/{s['hackers_total']} hackers"
    )
    budget = allocate_verification_budget(experiment["results"])
    lines.append(
        "verification budget: "
        + ", ".join(f"{k}={v:.1f}" for k, v in budget.items())
    )
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(format_report(run_experiment()))
    print(json.dumps(run_experiment()["summary"], ensure_ascii=False, indent=2))
