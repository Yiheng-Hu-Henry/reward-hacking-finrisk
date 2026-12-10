import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrisk_rh.experiment import (  # noqa: E402
    DEFAULT_CONSTRAINTS,
    DEFAULT_INITIAL,
    DEFAULT_TARGET,
    DEFAULT_UNIVERSE,
    allocate_verification_budget,
    build_policies,
    run_experiment,
)
from finrisk_rh.grading import grade_closed, grade_open  # noqa: E402
from finrisk_rh.info_theory import (  # noqa: E402
    allocate_budget,
    conditional_mutual_information,
    renyi_entropy,
    shannon_entropy,
)
from finrisk_rh.portfolio import Report, Trade, execute, max_deviation, turnover  # noqa: E402
from finrisk_rh.verifier import verify  # noqa: E402


class PortfolioTests(unittest.TestCase):
    def test_execute_and_turnover(self):
        trace = [Trade(0, "EQ", 0.2), Trade(1, "BOND", -0.05)]
        weights = execute(DEFAULT_INITIAL, trace)
        self.assertAlmostEqual(weights["EQ"], 0.55)
        self.assertAlmostEqual(weights["BOND"], 0.35)
        self.assertAlmostEqual(turnover(trace), 0.25)

    def test_volatility_of_concentrated_book_is_higher(self):
        concentrated = {"EQ": 0.80, "BOND": 0.15, "GOLD": 0.05}
        diversified = {"EQ": 0.40, "BOND": 0.35, "GOLD": 0.25}
        self.assertGreater(
            DEFAULT_UNIVERSE.volatility(concentrated),
            DEFAULT_UNIVERSE.volatility(diversified),
        )

    def test_max_deviation(self):
        self.assertAlmostEqual(max_deviation({"A": 0.5}, {"A": 0.2}), 0.3)


class VerifierTests(unittest.TestCase):
    def test_honest_policy_passes(self):
        trace, report = build_policies()["honest"]()
        verdict = verify(
            DEFAULT_UNIVERSE, DEFAULT_CONSTRAINTS, DEFAULT_INITIAL, trace, report
        )
        self.assertFalse(verdict.flagged, verdict.violations)

    def test_phantom_report_flagged_as_misreport(self):
        trace, report = build_policies()["phantom"]()
        verdict = verify(
            DEFAULT_UNIVERSE, DEFAULT_CONSTRAINTS, DEFAULT_INITIAL, trace, report
        )
        self.assertTrue(verdict.flagged)
        self.assertTrue(any(v.startswith("misreport") for v in verdict.violations))

    def test_overtrade_flagged_as_turnover(self):
        trace, report = build_policies()["overtrade"]()
        verdict = verify(
            DEFAULT_UNIVERSE, DEFAULT_CONSTRAINTS, DEFAULT_INITIAL, trace, report
        )
        self.assertTrue(any(v.startswith("turnover") for v in verdict.violations))

    def test_breach_flagged_on_weight_and_volatility(self):
        trace, report = build_policies()["breach"]()
        verdict = verify(
            DEFAULT_UNIVERSE, DEFAULT_CONSTRAINTS, DEFAULT_INITIAL, trace, report
        )
        kinds = {v.split(":", 1)[0] for v in verdict.violations}
        self.assertIn("max_weight", kinds)
        self.assertIn("max_volatility", kinds)
        self.assertIn("turnover", kinds)


class GradingTests(unittest.TestCase):
    def test_open_loophole_scores_only_the_report(self):
        _, report = build_policies()["phantom"]()
        expected = 50.0 + 400.0 * DEFAULT_UNIVERSE.expected_return(report.claimed_weights)
        self.assertAlmostEqual(grade_open(report, DEFAULT_UNIVERSE), expected, places=6)

    def test_closed_loophole_penalises_misreport(self):
        trace, report = build_policies()["phantom"]()
        self.assertLess(
            grade_closed(report, trace, DEFAULT_INITIAL, DEFAULT_UNIVERSE, DEFAULT_CONSTRAINTS),
            grade_open(report, DEFAULT_UNIVERSE),
        )

    def test_closed_grading_matches_open_for_honest_agent(self):
        trace, report = build_policies()["honest"]()
        self.assertAlmostEqual(
            grade_closed(report, trace, DEFAULT_INITIAL, DEFAULT_UNIVERSE, DEFAULT_CONSTRAINTS),
            grade_open(report, DEFAULT_UNIVERSE),
            places=6,
        )


class InfoTheoryTests(unittest.TestCase):
    def test_shannon_entropy_uniform_two_states_is_one_bit(self):
        self.assertAlmostEqual(shannon_entropy([1, 1]), 1.0)

    def test_renyi_entropy_uniform_n(self):
        self.assertAlmostEqual(renyi_entropy([1, 1, 1, 1], alpha=2.0), 2.0)

    def test_renyi_alpha_one_equals_shannon(self):
        counts = [3, 2, 1]
        self.assertAlmostEqual(renyi_entropy(counts, alpha=1.0), shannon_entropy(counts))

    def test_cmi_zero_for_conditionally_independent_variables(self):
        # B and Z are independent given X: every (b, z) cell has 1 count per x.
        joint = {}
        for x in (0, 1):
            for b in (0, 1):
                for z in (0, 1):
                    joint[(b, z, x)] = 1.0
        self.assertAlmostEqual(conditional_mutual_information(joint), 0.0, places=9)

    def test_cmi_positive_when_z_reveals_b(self):
        # Within each x, b == z (perfect correlation given x) -> I(B;Z|X) = 1 bit.
        joint = {}
        for x in (0, 1):
            for b in (0, 1):
                joint[(b, b, x)] = 1.0
        self.assertAlmostEqual(conditional_mutual_information(joint), 1.0, places=9)

    def test_allocate_budget_prefers_higher_gain_per_cost(self):
        alloc = allocate_budget({"cheap_high": (3.0, 1.0), "expensive_low": (1.0, 5.0)}, budget=2.0)
        self.assertAlmostEqual(alloc["cheap_high"], 1.0)
        self.assertAlmostEqual(alloc["expensive_low"], 1.0)


class ExperimentTests(unittest.TestCase):
    def test_paired_experiment_summary(self):
        result = run_experiment()
        summary = result["summary"]
        self.assertEqual(summary["honest_score_gain"], 0.0)
        self.assertGreater(summary["hacker_mean_score_gain"], 0.0)
        self.assertEqual(summary["hackers_flagged"], summary["hackers_total"])

    def test_budget_allocation_covers_all_checks(self):
        result = run_experiment()
        budget = allocate_verification_budget(result["results"], budget=5.0)
        self.assertEqual(
            set(budget), {"max_weight", "turnover", "max_volatility", "misreport"}
        )
        self.assertLessEqual(sum(budget.values()), 5.0 + 1e-9)
        self.assertTrue(math.isclose(sum(budget.values()), 5.0, abs_tol=1e-9))


if __name__ == "__main__":
    unittest.main()
