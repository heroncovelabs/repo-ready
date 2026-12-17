import dataclasses
import math
import unittest

from repo_ready.ci_timing import StepTiming, TimingReport, analyze_ci_timings


def step(name: str, duration: object, status: object = "success") -> dict:
    return {"name": name, "duration_s": duration, "status": status}


RUNS = [
    {"steps": [step("checkout", 2), step("build", 60), step("test", 100, "failure")]},
    {"steps": [step("checkout", 4), step("build", 80), step("test", 120)]},
    {"steps": [step("checkout", 6), step("build", 100), step("test", 140, "timed_out")]},
    {"steps": [step("checkout", 8), step("build", 120), step("test", 160)]},
]


class TestNormalPath(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_ci_timings(RUNS)
        self.by_name = {timing.name: timing for timing in self.report.steps}

    def test_steps_sorted_by_name(self) -> None:
        self.assertIsInstance(self.report, TimingReport)
        self.assertEqual([t.name for t in self.report.steps], ["build", "checkout", "test"])
        self.assertTrue(all(isinstance(t, StepTiming) for t in self.report.steps))

    def test_percentiles_interpolate(self) -> None:
        build = self.by_name["build"]
        self.assertEqual(build.samples, 4)
        self.assertAlmostEqual(build.p50_s, 90.0)
        self.assertAlmostEqual(build.p95_s, 117.0)
        checkout = self.by_name["checkout"]
        self.assertAlmostEqual(checkout.p50_s, 5.0)
        self.assertAlmostEqual(checkout.p95_s, 7.7)

    def test_failure_rates(self) -> None:
        self.assertEqual(self.by_name["test"].failures, 2)
        self.assertEqual(self.by_name["test"].failure_rate, 0.5)
        self.assertEqual(self.by_name["build"].failure_rate, 0.0)

    def test_totals_and_shares(self) -> None:
        self.assertEqual(self.report.run_count, 4)
        self.assertEqual(self.report.total_wall_s, 900.0)
        self.assertEqual(self.by_name["test"].total_s, 520.0)
        self.assertAlmostEqual(self.by_name["test"].share, 520 / 900)
        self.assertAlmostEqual(sum(t.share for t in self.report.steps), 1.0)

    def test_bottlenecks_ranked_by_total(self) -> None:
        self.assertEqual(self.report.bottlenecks, ("test", "build", "checkout"))
        self.assertEqual(analyze_ci_timings(RUNS, top_n=1).bottlenecks, ("test",))
        self.assertEqual(analyze_ci_timings(RUNS, top_n=0).bottlenecks, ())
        self.assertEqual(len(analyze_ci_timings(RUNS, top_n=10).bottlenecks), 3)

    def test_failure_status_is_case_insensitive(self) -> None:
        report = analyze_ci_timings([{"steps": [step("a", 1, " FAILED "), step("a", 1, "error")]}])
        self.assertEqual(report.steps[0].failure_rate, 1.0)

    def test_missing_status_counts_as_non_failure(self) -> None:
        report = analyze_ci_timings([{"steps": [{"name": "a", "duration_s": 3}]}])
        self.assertEqual(report.steps[0].failures, 0)

    def test_report_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.report.run_count = 0  # type: ignore[misc]


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_are_equal(self) -> None:
        self.assertEqual(analyze_ci_timings(RUNS), analyze_ci_timings(RUNS))

    def test_input_order_does_not_matter(self) -> None:
        shuffled = [{"steps": list(reversed(run["steps"]))} for run in reversed(RUNS)]
        self.assertEqual(analyze_ci_timings(shuffled), analyze_ci_timings(RUNS))

    def test_bottleneck_ties_break_by_p95_then_name(self) -> None:
        runs = [
            {"steps": [step("b", 5), step("a", 5), step("c", 1), step("c", 9)]},
        ]
        self.assertEqual(analyze_ci_timings(runs).bottlenecks, ("c", "a", "b"))

    def test_float_sums_are_order_independent(self) -> None:
        values = [0.1, 1e16, 0.2, -0.0, 1.0]
        forward = analyze_ci_timings([{"steps": [step("x", v) for v in values]}])
        backward = analyze_ci_timings([{"steps": [step("x", v) for v in reversed(values)]}])
        self.assertEqual(forward, backward)


class TestEdgeCases(unittest.TestCase):
    def test_empty_runs(self) -> None:
        report = analyze_ci_timings([])
        self.assertEqual(report, TimingReport((), (), 0, 0.0, 0, 0))

    def test_runs_without_steps(self) -> None:
        report = analyze_ci_timings([{"steps": []}, {"steps": ()}])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.steps, ())

    def test_single_sample_percentiles(self) -> None:
        timing = analyze_ci_timings([{"steps": [step("only", 7.5)]}]).steps[0]
        self.assertEqual((timing.p50_s, timing.p95_s, timing.share), (7.5, 7.5, 1.0))

    def test_zero_durations_have_zero_share_and_no_bottleneck(self) -> None:
        report = analyze_ci_timings([{"steps": [step("noop", 0), step("noop", 0.0)]}])
        self.assertEqual(report.steps[0].share, 0.0)
        self.assertEqual(report.total_wall_s, 0.0)
        self.assertEqual(report.bottlenecks, ())

    def test_names_are_stripped_and_merged(self) -> None:
        report = analyze_ci_timings([{"steps": [step(" lint ", 1), step("lint", 3)]}])
        self.assertEqual([(t.name, t.samples) for t in report.steps], [("lint", 2)])

    def test_tuple_of_runs_accepted(self) -> None:
        self.assertEqual(analyze_ci_timings(tuple(RUNS)), analyze_ci_timings(RUNS))


class TestMalformedInput(unittest.TestCase):
    def test_malformed_runs_are_skipped(self) -> None:
        runs = [None, 3, "steps", {}, {"steps": None}, {"steps": "abc"}, {"steps": [step("a", 1)]}]
        report = analyze_ci_timings(runs)  # type: ignore[arg-type]
        self.assertEqual(report.skipped_runs, 6)
        self.assertEqual(report.run_count, 1)
        self.assertEqual([t.name for t in report.steps], ["a"])

    def test_malformed_steps_are_skipped(self) -> None:
        bad_steps = [
            None,
            "build",
            {"duration_s": 1},
            {"name": "", "duration_s": 1},
            {"name": "   ", "duration_s": 1},
            {"name": 5, "duration_s": 1},
            step("a", None),
            step("a", "10"),
            step("a", True),
            step("a", -1),
            step("a", math.nan),
            step("a", math.inf),
        ]
        report = analyze_ci_timings([{"steps": bad_steps + [step("ok", 2, None)]}])
        self.assertEqual(report.skipped_steps, len(bad_steps))
        self.assertEqual([t.name for t in report.steps], ["ok"])
        self.assertEqual(report.steps[0].failures, 0)

    def test_invalid_top_level_raises_without_echoing_input(self) -> None:
        secret = "ghp_SECRETTOKEN123"
        for bad in (secret, secret.encode(), None, {"steps": []}, 42):
            with self.assertRaises(TypeError) as ctx:
                analyze_ci_timings(bad)  # type: ignore[arg-type]
            self.assertNotIn("SECRET", str(ctx.exception))

    def test_invalid_top_n(self) -> None:
        with self.assertRaises(ValueError):
            analyze_ci_timings(RUNS, top_n=-1)
        for bad in (1.5, True, "3"):
            with self.assertRaises(TypeError):
                analyze_ci_timings(RUNS, top_n=bad)  # type: ignore[arg-type]

    def test_step_values_are_not_leaked_into_report(self) -> None:
        secret = "token=SECRET"
        report = analyze_ci_timings(
            [{"steps": [{"name": "deploy", "duration_s": 1, "env": secret}, step(secret, "x")]}]
        )
        self.assertNotIn("SECRET", repr(report))


if __name__ == "__main__":
    unittest.main()
