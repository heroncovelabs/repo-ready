import copy
import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.repo_ops_benchmark_regression_gate import (
    IMPROVED,
    MISSING,
    NEW,
    REGRESSED,
    SIGNATURE,
    STATUSES,
    UNCHANGED,
    BenchmarkComparison,
    GateReport,
    ToleranceBand,
    evaluateBenchmarkRegressionGate,
    renderGateSummary,
)


def _statuses(report):
    return {item.name: item.status for item in report.comparisons}


class TestToleranceBand(unittest.TestCase):
    def test_defaults(self) -> None:
        band = ToleranceBand()
        self.assertEqual((band.relative, band.absolute), (0.05, 0.0))

    def test_allowance_takes_larger_of_relative_and_absolute(self) -> None:
        band = ToleranceBand(relative=0.25, absolute=0.1)
        self.assertEqual(band.allowance(2.0), 0.5)
        self.assertEqual(band.allowance(0.2), 0.1)

    def test_integers_are_coerced_to_float(self) -> None:
        band = ToleranceBand(relative=0, absolute=1)
        self.assertIsInstance(band.relative, float)
        self.assertIsInstance(band.absolute, float)

    def test_rejects_non_numbers(self) -> None:
        for bad in ("0.1", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ToleranceBand(relative=bad)
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ToleranceBand(absolute=bad)

    def test_rejects_negative_or_non_finite(self) -> None:
        for bad in (-0.01, math.nan, math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ToleranceBand(relative=bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ToleranceBand(absolute=bad)

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            ToleranceBand().relative = 1.0  # type: ignore[misc]


class TestClassification(unittest.TestCase):
    def test_within_band_is_unchanged(self) -> None:
        report = evaluateBenchmarkRegressionGate(
            {"parse": [2.0]}, {"parse": [2.25]}, default_band=ToleranceBand(relative=0.25)
        )
        self.assertEqual(_statuses(report), {"parse": UNCHANGED})
        self.assertTrue(report.passed)

    def test_exact_band_edge_is_unchanged(self) -> None:
        band = ToleranceBand(relative=0.25)
        slower = evaluateBenchmarkRegressionGate({"a": [2.0]}, {"a": [2.5]}, default_band=band)
        faster = evaluateBenchmarkRegressionGate({"a": [2.0]}, {"a": [1.5]}, default_band=band)
        self.assertEqual(_statuses(slower), {"a": UNCHANGED})
        self.assertEqual(_statuses(faster), {"a": UNCHANGED})

    def test_beyond_band_is_regressed(self) -> None:
        report = evaluateBenchmarkRegressionGate(
            {"parse": [2.0]}, {"parse": [2.75]}, default_band=ToleranceBand(relative=0.25)
        )
        item = report.comparisons[0]
        self.assertEqual(item.status, REGRESSED)
        self.assertEqual((item.baseline, item.candidate, item.delta, item.allowed), (2.0, 2.75, 0.75, 0.5))
        self.assertFalse(report.passed)
        self.assertEqual(report.failures, (item,))

    def test_beyond_band_faster_is_improved(self) -> None:
        report = evaluateBenchmarkRegressionGate(
            {"parse": [2.0]}, {"parse": [1.0]}, default_band=ToleranceBand(relative=0.25)
        )
        self.assertEqual(_statuses(report), {"parse": IMPROVED})
        self.assertEqual(report.comparisons[0].delta, -1.0)
        self.assertTrue(report.passed)

    def test_absolute_floor_absorbs_noise_on_tiny_timings(self) -> None:
        baseline = {"tiny": [0.001]}
        candidate = {"tiny": [0.003]}
        relative_only = evaluateBenchmarkRegressionGate(baseline, candidate)
        with_floor = evaluateBenchmarkRegressionGate(
            baseline, candidate, default_band=ToleranceBand(relative=0.05, absolute=0.01)
        )
        self.assertEqual(_statuses(relative_only), {"tiny": REGRESSED})
        self.assertEqual(_statuses(with_floor), {"tiny": UNCHANGED})

    def test_zero_band_flags_any_change(self) -> None:
        band = ToleranceBand(relative=0.0)
        report = evaluateBenchmarkRegressionGate(
            {"a": [1.0], "b": [1.0], "c": [1.0]},
            {"a": [1.0], "b": [1.5], "c": [0.5]},
            default_band=band,
        )
        self.assertEqual(_statuses(report), {"a": UNCHANGED, "b": REGRESSED, "c": IMPROVED})

    def test_zero_baseline_uses_absolute_band(self) -> None:
        band = ToleranceBand(relative=0.5, absolute=0.25)
        report = evaluateBenchmarkRegressionGate(
            {"a": [0.0], "b": [0]}, {"a": [0.25], "b": [0.5]}, default_band=band
        )
        self.assertEqual(_statuses(report), {"a": UNCHANGED, "b": REGRESSED})


class TestSamples(unittest.TestCase):
    def test_median_damps_outliers(self) -> None:
        report = evaluateBenchmarkRegressionGate(
            {"parse": [1.0, 1.0, 1.0]}, {"parse": [1.0, 9.0, 1.0]}
        )
        self.assertEqual(_statuses(report), {"parse": UNCHANGED})
        self.assertEqual(report.comparisons[0].candidate, 1.0)

    def test_even_sample_count_uses_mean_of_middle_pair(self) -> None:
        report = evaluateBenchmarkRegressionGate({"a": [4.0, 1.0, 2.0, 3.0]}, {"a": (2.5,)})
        self.assertEqual(report.comparisons[0].baseline, 2.5)
        self.assertEqual(report.comparisons[0].status, UNCHANGED)

    def test_sample_order_does_not_matter(self) -> None:
        first = evaluateBenchmarkRegressionGate({"a": [1.0, 2.0, 3.0]}, {"a": [3.0, 2.0, 1.0]})
        second = evaluateBenchmarkRegressionGate({"a": [3.0, 1.0, 2.0]}, {"a": [2.0, 1.0, 3.0]})
        self.assertEqual(first, second)


class TestPresence(unittest.TestCase):
    def test_missing_candidate_fails_by_default(self) -> None:
        report = evaluateBenchmarkRegressionGate({"a": [1.0], "b": [1.0]}, {"a": [1.0]})
        self.assertEqual(
            report.comparisons[1], BenchmarkComparison("b", MISSING, 1.0, None, None, None)
        )
        self.assertFalse(report.passed)

    def test_missing_candidate_can_be_allowed(self) -> None:
        report = evaluateBenchmarkRegressionGate(
            {"a": [1.0], "b": [1.0]}, {"a": [1.0]}, fail_on_missing=False
        )
        self.assertEqual(_statuses(report)["b"], MISSING)
        self.assertTrue(report.passed)

    def test_new_benchmark_never_fails(self) -> None:
        report = evaluateBenchmarkRegressionGate({}, {"fresh": [5.0]})
        self.assertEqual(
            report.comparisons, (BenchmarkComparison("fresh", NEW, None, 5.0, None, None),)
        )
        self.assertTrue(report.passed)

    def test_empty_inputs_pass(self) -> None:
        report = evaluateBenchmarkRegressionGate({}, {})
        self.assertEqual(report.comparisons, ())
        self.assertTrue(report.passed)


class TestBandOverrides(unittest.TestCase):
    def test_override_applies_only_to_named_benchmark(self) -> None:
        report = evaluateBenchmarkRegressionGate(
            {"noisy": [1.0], "stable": [1.0]},
            {"noisy": [1.5], "stable": [1.5]},
            default_band=ToleranceBand(relative=0.25),
            bands={"noisy": ToleranceBand(relative=0.75)},
        )
        self.assertEqual(_statuses(report), {"noisy": UNCHANGED, "stable": REGRESSED})
        self.assertEqual(report.comparisons[0].allowed, 0.75)

    def test_override_for_unknown_benchmark_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown benchmark"):
            evaluateBenchmarkRegressionGate(
                {"a": [1.0]}, {"a": [1.0]}, bands={"typo": ToleranceBand()}
            )

    def test_override_for_new_benchmark_is_accepted(self) -> None:
        report = evaluateBenchmarkRegressionGate(
            {}, {"fresh": [1.0]}, bands={"fresh": ToleranceBand(relative=0.5)}
        )
        self.assertEqual(_statuses(report), {"fresh": NEW})

    def test_bad_band_types_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluateBenchmarkRegressionGate({}, {}, default_band=0.05)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluateBenchmarkRegressionGate({}, {}, bands=[("a", ToleranceBand())])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluateBenchmarkRegressionGate(
                {"a": [1.0]}, {"a": [1.0]}, bands={"a": 0.1}  # type: ignore[dict-item]
            )


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_timings_raise_type_error(self) -> None:
        for bad in (None, [], [("a", [1.0])], "a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                evaluateBenchmarkRegressionGate(bad, {})
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                evaluateBenchmarkRegressionGate({}, bad)

    def test_blank_or_non_string_names_raise_value_error(self) -> None:
        for bad in ("", "   ", 3, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluateBenchmarkRegressionGate({bad: [1.0]}, {})

    def test_samples_must_be_list_or_tuple(self) -> None:
        for bad in (1.0, "1.0", {1.0}, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                evaluateBenchmarkRegressionGate({"a": bad}, {})

    def test_empty_samples_raise_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one sample"):
            evaluateBenchmarkRegressionGate({}, {"a": []})

    def test_non_numeric_samples_raise_type_error(self) -> None:
        for bad in ("1.0", None, True, [1.0]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                evaluateBenchmarkRegressionGate({"a": [1.0, bad]}, {})

    def test_negative_or_non_finite_samples_raise_value_error(self) -> None:
        for bad in (-1.0, math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, r"candidate\['a'\]\[1\]"):
                evaluateBenchmarkRegressionGate({}, {"a": [1.0, bad]})

    def test_fail_on_missing_must_be_boolean(self) -> None:
        with self.assertRaises(TypeError):
            evaluateBenchmarkRegressionGate({}, {}, fail_on_missing=1)  # type: ignore[arg-type]


class TestDeterminism(unittest.TestCase):
    def test_comparisons_are_sorted_by_name(self) -> None:
        report = evaluateBenchmarkRegressionGate(
            {"zeta": [1.0], "alpha": [1.0]}, {"mid": [1.0], "alpha": [1.0]}
        )
        self.assertEqual([item.name for item in report.comparisons], ["alpha", "mid", "zeta"])

    def test_input_order_and_repeat_calls_are_stable(self) -> None:
        baseline = {"b": [1.0, 1.1], "a": [2.0]}
        candidate = {"a": [2.5], "b": [1.0, 1.2]}
        first = evaluateBenchmarkRegressionGate(baseline, candidate)
        reordered = evaluateBenchmarkRegressionGate(dict(reversed(baseline.items())), candidate)
        self.assertEqual(first, reordered)
        self.assertEqual(first, evaluateBenchmarkRegressionGate(baseline, candidate))

    def test_inputs_are_not_mutated(self) -> None:
        baseline = {"a": [3.0, 1.0, 2.0]}
        candidate = {"a": [2.0, 1.0]}
        snapshot = copy.deepcopy((baseline, candidate))
        evaluateBenchmarkRegressionGate(baseline, candidate)
        self.assertEqual((baseline, candidate), snapshot)


class TestReport(unittest.TestCase):
    def setUp(self) -> None:
        self.report = evaluateBenchmarkRegressionGate(
            {"build": [2.0], "lint": [1.0], "test": [4.0]},
            {"build": [3.0], "test": [2.0], "docs": [0.5]},
            default_band=ToleranceBand(relative=0.25),
        )

    def test_counts_cover_every_status_in_order(self) -> None:
        self.assertEqual(list(self.report.counts()), list(STATUSES))
        self.assertEqual(
            self.report.counts(),
            {REGRESSED: 1, MISSING: 1, IMPROVED: 1, UNCHANGED: 0, NEW: 1},
        )

    def test_to_dict_is_plain_data(self) -> None:
        data = self.report.to_dict()
        self.assertFalse(data["passed"])
        self.assertEqual(data["comparisons"][0], {
            "name": "build",
            "status": REGRESSED,
            "baseline": 2.0,
            "candidate": 3.0,
            "delta": 1.0,
            "allowed": 0.5,
        })
        self.assertEqual([item["name"] for item in data["comparisons"]], ["build", "docs", "lint", "test"])

    def test_report_is_frozen(self) -> None:
        self.assertIsInstance(self.report, GateReport)
        with self.assertRaises(FrozenInstanceError):
            self.report.comparisons = ()  # type: ignore[misc]


class TestRenderSummary(unittest.TestCase):
    def test_failing_summary(self) -> None:
        report = evaluateBenchmarkRegressionGate(
            {"build": [2.0], "lint": [1.0]},
            {"build": [3.0]},
            default_band=ToleranceBand(relative=0.25),
        )
        self.assertEqual(
            renderGateSummary(report),
            "Benchmark regression gate: FAIL "
            "(regressed=1, missing=1, improved=0, unchanged=0, new=0)\n"
            "- build: regressed baseline=2.000000s candidate=3.000000s "
            "delta=+1.000000s allowed=0.500000s\n"
            "- lint: missing baseline=1.000000s candidate=- delta=- allowed=-\n"
            "\n"
            "-- The Ormas team",
        )

    def test_passing_summary_is_signed(self) -> None:
        summary = renderGateSummary(evaluateBenchmarkRegressionGate({}, {}))
        self.assertTrue(summary.startswith("Benchmark regression gate: PASS"))
        self.assertTrue(summary.endswith(f"-- {SIGNATURE}"))
        self.assertEqual(SIGNATURE, "The Ormas team")

    def test_rejects_non_report(self) -> None:
        with self.assertRaises(TypeError):
            renderGateSummary({"passed": True})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
