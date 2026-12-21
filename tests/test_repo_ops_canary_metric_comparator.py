import json
import math
import unittest

from repo_ready.repo_ops_canary_metric_comparator import (
    HOLD,
    PROMOTE,
    ROLLBACK,
    CanaryThresholds,
    compare_canary,
    format_canary_report_md,
    parse_snapshot,
)


def snap(latency=None, errors=0, requests=None):
    data = {"latency": latency or {100: 1000, 110: 0, 125: 0, 200: 0, "+Inf": 0}}
    if errors:
        data["errors"] = {"500": errors}
    if requests is not None:
        data["requests"] = requests
    return data


def at(bound, count=1000):
    latency = {100: 0, 110: 0, 125: 0, 200: 0, "+Inf": 0}
    latency[bound] = count
    return snap(latency)


class TestVerdicts(unittest.TestCase):
    def test_identical_snapshots_promote(self) -> None:
        result = compare_canary(snap(errors=5), snap(errors=5))
        self.assertEqual(result.verdict, PROMOTE)
        self.assertEqual(result.reasons, ())
        self.assertEqual([q.canary for q in result.quantiles], [100.0] * 3)

    def test_improvement_promotes(self) -> None:
        self.assertEqual(compare_canary(at(200), at(100)).verdict, PROMOTE)
        self.assertEqual(compare_canary(snap(errors=50), snap()).verdict, PROMOTE)

    def test_error_rate_boundaries_are_exact(self) -> None:
        cases = [(15, PROMOTE), (16, HOLD), (30, HOLD), (31, ROLLBACK)]
        for errors, expected in cases:
            with self.subTest(errors=errors):
                result = compare_canary(snap(errors=10), snap(errors=errors))
                self.assertEqual(result.verdict, expected)

    def test_latency_ratio_boundaries(self) -> None:
        cases = [(110, PROMOTE), (125, HOLD), (200, ROLLBACK)]
        for bound, expected in cases:
            with self.subTest(bound=bound):
                self.assertEqual(compare_canary(at(100), at(bound)).verdict, expected)

    def test_tail_only_regression(self) -> None:
        canary = snap({100: 980, 110: 0, 125: 0, 200: 20, "+Inf": 0})
        result = compare_canary(snap(), canary)
        self.assertEqual(
            [q.verdict for q in result.quantiles], [PROMOTE, PROMOTE, ROLLBACK]
        )
        self.assertEqual(result.verdict, ROLLBACK)

    def test_most_severe_signal_wins(self) -> None:
        canary = at(125)
        canary["errors"] = {"timeout": 100}
        result = compare_canary(at(100), canary)
        self.assertEqual(result.verdict, ROLLBACK)
        self.assertEqual(len(result.reasons), 4)

    def test_custom_thresholds(self) -> None:
        limits = CanaryThresholds(
            latency_hold_ratio=2, latency_rollback_ratio=3, quantiles=(0.5,)
        )
        self.assertEqual(compare_canary(at(100), at(200), limits).verdict, PROMOTE)


class TestOverflow(unittest.TestCase):
    def test_both_in_overflow_holds(self) -> None:
        self.assertEqual(compare_canary(at("+Inf"), at("+Inf")).verdict, HOLD)

    def test_finite_canary_against_overflow_baseline_promotes(self) -> None:
        self.assertEqual(compare_canary(at("+Inf"), at(100)).verdict, PROMOTE)

    def test_overflow_canary_far_above_baseline_rolls_back(self) -> None:
        self.assertEqual(compare_canary(at(100), at("+Inf")).verdict, ROLLBACK)

    def test_overflow_canary_near_baseline_holds(self) -> None:
        self.assertEqual(compare_canary(at(200), at("+Inf")).verdict, HOLD)

    def test_to_dict_is_strict_json(self) -> None:
        data = compare_canary(at(100), at("+Inf")).to_dict()
        json.dumps(data, allow_nan=False)
        self.assertEqual(data["quantiles"][0]["canary"], "+Inf")


class TestInsufficientData(unittest.TestCase):
    def test_small_canary_holds_even_when_failing(self) -> None:
        canary = at(200, count=99)
        canary["errors"] = {"500": 99}
        result = compare_canary(at(100), canary)
        self.assertEqual(result.verdict, HOLD)
        self.assertEqual(result.quantiles, ())
        self.assertIn("canary has 99 requests; needs 100", result.reasons)

    def test_empty_histograms_hold(self) -> None:
        result = compare_canary(at(100, count=0), at(100, count=0))
        self.assertEqual(result.verdict, HOLD)
        self.assertIsNone(result.canary_error_rate)
        self.assertIn("n/a", format_canary_report_md(result))

    def test_requests_without_latency_holds(self) -> None:
        canary = at(100, count=0)
        canary["requests"] = 500
        self.assertEqual(compare_canary(at(100), canary).verdict, HOLD)


class TestInput(unittest.TestCase):
    def test_json_string_bounds_and_order_are_equivalent(self) -> None:
        first = parse_snapshot({"latency": {"200": 1, "+Inf": 0, "50.5": 2}})
        second = parse_snapshot({"latency": {50.5: 2, 200: 1, math.inf: 0}})
        self.assertEqual(first, second)

    def test_mismatched_bounds_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "bounds differ"):
            compare_canary(snap(), snap({100: 1000}))

    def test_invalid_snapshots(self) -> None:
        cases = [
            (None, TypeError),
            ({}, TypeError),
            ({"latency": {}}, ValueError),
            ({"latency": {0: 1}}, ValueError),
            ({"latency": {"-Inf": 1}}, ValueError),
            ({"latency": {"nan": 1}}, ValueError),
            ({"latency": {"1e999": 1}}, ValueError),
            ({"latency": {10**400: 1}}, ValueError),
            ({"latency": {"fast": 1}}, ValueError),
            ({"latency": {True: 1}}, TypeError),
            ({"latency": {1: 1, "1.0": 1}}, ValueError),
            ({"latency": {1: -1}}, ValueError),
            ({"latency": {1: 1.5}}, TypeError),
            ({"latency": {1: True}}, TypeError),
            ({"latency": {1: 1}, "errors": []}, TypeError),
            ({"latency": {1: 1}, "errors": {500: 1}}, TypeError),
            ({"latency": {1: 1}, "errors": {" ": 1}}, ValueError),
            ({"latency": {1: 1}, "errors": {"500": 2}}, ValueError),
            ({"latency": {1: 1}, "requests": -1}, ValueError),
            ({"latency": {1: 1}, "request": 1}, ValueError),
        ]
        for data, error in cases:
            with self.subTest(data=str(data)[:80]):
                with self.assertRaises(error):
                    parse_snapshot(data)

    def test_invalid_thresholds(self) -> None:
        cases = [
            {"min_requests": 0},
            {"error_rate_hold_delta": 0.5},
            {"error_rate_rollback_delta": math.nan},
            {"latency_hold_ratio": 0.9},
            {"latency_rollback_ratio": math.inf},
            {"quantiles": ()},
            {"quantiles": (0.0,)},
            {"quantiles": (0.9, 0.5)},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    CanaryThresholds(**kwargs)
        with self.assertRaises(TypeError):
            CanaryThresholds(min_requests=1.5)
        with self.assertRaises(TypeError):
            compare_canary(snap(), snap(), {})


class TestReport(unittest.TestCase):
    def test_report_is_deterministic_and_signed(self) -> None:
        canary = snap()
        canary["errors"] = {"timeout": 30, "a|b": 1}
        result = compare_canary(snap(errors=2), canary)
        report = format_canary_report_md(result)
        self.assertEqual(
            report, format_canary_report_md(compare_canary(snap(errors=2), canary))
        )
        self.assertEqual(
            result.error_classes, (("500", 2, 0), ("a|b", 0, 1), ("timeout", 0, 30))
        )
        self.assertIn("**Verdict:** rollback", report)
        self.assertIn("| Errors: a\\|b | 0 | 1 |", report)
        self.assertTrue(report.endswith("Graded by The Ormas team.\n"))


if __name__ == "__main__":
    unittest.main()
