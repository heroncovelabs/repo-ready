import math
import unittest

from repo_ready.ops_tools_probe_quorum_evaluator import (
    ALERT,
    HEALTHY,
    INSUFFICIENT_DATA,
    SUPPRESSED,
    ProbeObservation,
    QuorumPolicy,
    QuorumReport,
    evaluate_quorum,
)

NOW = 1_000.0
PUBLIC = "public repo landing page"
PRIVATE = "private repo clone endpoint"


def obs(region: str, success: bool, target: str = PUBLIC, at: float = NOW) -> ProbeObservation:
    return ProbeObservation(target=target, region=region, success=success, observed_at=at)


def single(observations: list[ProbeObservation], policy: QuorumPolicy | None = None):
    report = evaluate_quorum(observations, NOW, policy)
    assert len(report.targets) == 1
    return report.targets[0]


class TestVerdicts(unittest.TestCase):
    def test_all_regions_pass_is_healthy(self) -> None:
        verdict = single([obs("us-east", True), obs("eu-west", True), obs("ap-south", True)])
        self.assertEqual(verdict.verdict, HEALTHY)
        self.assertEqual(verdict.passing_regions, ("ap-south", "eu-west", "us-east"))
        self.assertEqual(verdict.failing_regions, ())
        self.assertEqual(verdict.reason, "all 3 reporting region(s) pass")

    def test_single_vantage_failure_is_suppressed(self) -> None:
        verdict = single([obs("us-east", False), obs("eu-west", True), obs("ap-south", True)])
        self.assertEqual(verdict.verdict, SUPPRESSED)
        self.assertEqual(verdict.failing_regions, ("us-east",))
        self.assertIn("below quorum", verdict.reason)
        self.assertIn("50%", verdict.reason)

    def test_multi_region_failure_alerts(self) -> None:
        verdict = single([obs("us-east", False), obs("eu-west", False), obs("ap-south", True)])
        self.assertEqual(verdict.verdict, ALERT)
        self.assertEqual(verdict.failing_regions, ("eu-west", "us-east"))
        self.assertEqual(verdict.reason, "2 of 3 region(s) failing meets quorum")

    def test_enough_regions_but_low_share_is_suppressed(self) -> None:
        regions = [obs(f"r{i}", True) for i in range(4)] + [obs("x1", False), obs("x2", False)]
        verdict = single(regions)
        self.assertEqual(verdict.verdict, SUPPRESSED)
        self.assertEqual(verdict.reporting_regions, 6)

    def test_fraction_boundary_is_inclusive(self) -> None:
        verdict = single([obs("a", False), obs("b", False), obs("c", True), obs("d", True)])
        self.assertEqual(verdict.verdict, ALERT)

    def test_too_few_regions_is_insufficient_data(self) -> None:
        verdict = single([obs("us-east", False)])
        self.assertEqual(verdict.verdict, INSUFFICIENT_DATA)
        self.assertEqual(verdict.reason, "1 fresh region(s) reporting, need at least 2")

    def test_custom_policy_single_region_alerts(self) -> None:
        policy = QuorumPolicy(min_failing_regions=1, min_failing_fraction=0.3, min_reporting_regions=1)
        verdict = single([obs("us-east", False), obs("eu-west", True)], policy)
        self.assertEqual(verdict.verdict, ALERT)


class TestFreshnessAndDeduplication(unittest.TestCase):
    def test_stale_regions_are_ignored(self) -> None:
        verdict = single(
            [obs("us-east", False, at=NOW - 301), obs("eu-west", False), obs("ap-south", True)]
        )
        self.assertEqual(verdict.stale_regions, ("us-east",))
        self.assertEqual(verdict.verdict, SUPPRESSED)

    def test_max_age_boundary_is_fresh(self) -> None:
        verdict = single([obs("a", False, at=NOW - 300), obs("b", False)])
        self.assertEqual(verdict.stale_regions, ())
        self.assertEqual(verdict.verdict, ALERT)

    def test_all_stale_is_insufficient_data(self) -> None:
        verdict = single([obs("a", False, at=0), obs("b", False, at=0)])
        self.assertEqual(verdict.verdict, INSUFFICIENT_DATA)
        self.assertEqual(verdict.stale_regions, ("a", "b"))

    def test_latest_observation_per_region_wins(self) -> None:
        verdict = single(
            [obs("a", False, at=NOW - 10), obs("a", True, at=NOW - 5), obs("b", False)]
        )
        self.assertEqual(verdict.failing_regions, ("b",))
        self.assertEqual(verdict.passing_regions, ("a",))
        self.assertEqual(verdict.verdict, SUPPRESSED)

    def test_failure_wins_timestamp_tie_regardless_of_order(self) -> None:
        forward = [obs("a", True), obs("a", False), obs("b", False)]
        result = single(forward)
        self.assertEqual(result, single(list(reversed(forward))))
        self.assertEqual(result.failing_regions, ("a", "b"))

    def test_region_names_are_normalised(self) -> None:
        verdict = single([obs(" EU-West ", False, at=NOW - 1), obs("eu-west", True)])
        self.assertEqual(verdict.passing_regions, ("eu-west",))
        self.assertEqual(verdict.verdict, INSUFFICIENT_DATA)


class TestReport(unittest.TestCase):
    def test_targets_are_sorted_and_grouped(self) -> None:
        report = evaluate_quorum(
            [
                obs("a", False, target=PUBLIC),
                obs("b", False, target=PUBLIC),
                obs("a", False, target=PRIVATE),
                obs("b", True, target=PRIVATE),
                obs("c", True, target=PRIVATE),
            ],
            NOW,
        )
        self.assertEqual([item.target for item in report.targets], [PRIVATE, PUBLIC])
        self.assertEqual([item.target for item in report.alerts], [PUBLIC])
        self.assertEqual([item.target for item in report.suppressed], [PRIVATE])

    def test_empty_input_yields_empty_report(self) -> None:
        report = evaluate_quorum([], NOW)
        self.assertEqual(report, QuorumReport(()))
        self.assertEqual(report.to_dict()["counts"], {HEALTHY: 0, SUPPRESSED: 0, ALERT: 0, INSUFFICIENT_DATA: 0})

    def test_to_dict_is_deterministic(self) -> None:
        observations = [obs("b", False), obs("a", False), obs("c", True, at=NOW - 400)]
        first = evaluate_quorum(observations, NOW).to_dict()
        second = evaluate_quorum(list(reversed(observations)), NOW).to_dict()
        self.assertEqual(first, second)
        self.assertEqual(
            first["targets"],
            [
                {
                    "target": PUBLIC,
                    "verdict": ALERT,
                    "failing_regions": ["a", "b"],
                    "passing_regions": [],
                    "stale_regions": ["c"],
                    "reason": "2 of 2 region(s) failing meets quorum",
                }
            ],
        )
        self.assertEqual(first["counts"][ALERT], 1)

    def test_accepts_generator(self) -> None:
        report = evaluate_quorum((obs(r, True) for r in ("a", "b")), NOW)
        self.assertEqual(report.targets[0].verdict, HEALTHY)

    def test_by_verdict_rejects_unknown(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_quorum([], NOW).by_verdict("unknown")


class TestInvalidInput(unittest.TestCase):
    def test_observation_validation(self) -> None:
        with self.assertRaises(ValueError):
            ProbeObservation("  ", "a", True, 0)
        with self.assertRaises(TypeError):
            ProbeObservation(PUBLIC, None, True, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ProbeObservation(PUBLIC, "a", "yes", 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ProbeObservation(PUBLIC, "a", True, True)
        for bad in (-1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                ProbeObservation(PUBLIC, "a", True, bad)

    def test_policy_validation(self) -> None:
        with self.assertRaises(TypeError):
            QuorumPolicy(min_failing_regions=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            QuorumPolicy(min_reporting_regions=True)
        with self.assertRaises(ValueError):
            QuorumPolicy(min_failing_regions=0)
        with self.assertRaises(ValueError):
            QuorumPolicy(min_failing_regions=3, min_reporting_regions=2)
        for fraction in (0, 1.5, math.nan):
            with self.assertRaises(ValueError):
                QuorumPolicy(min_failing_fraction=fraction)
        with self.assertRaises(ValueError):
            QuorumPolicy(max_age_s=0)

    def test_evaluate_validation(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_quorum([("public repo", "a", True, 0)], NOW)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            evaluate_quorum([], NOW, policy={"min_failing_regions": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_quorum([], -1)
        with self.assertRaises(ValueError):
            evaluate_quorum([obs("a", True, at=NOW + 1)], NOW)


if __name__ == "__main__":
    unittest.main()
