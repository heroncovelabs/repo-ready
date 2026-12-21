import math
import unittest

from repo_ready.repo_ops_slo_burn_rate_calculator import (
    DEFAULT_WINDOWS,
    AvailabilitySample,
    BurnWindow,
    burn_rate,
    evaluate_burn_rates,
)

HOUR = 3600.0
NOW = 100 * HOUR


def steady(error_ratio: float, *, start: float, end: float, step: float = 60.0):
    """One sample per ``step`` seconds in ``(start, end]`` at ``error_ratio``."""
    samples = []
    timestamp = start + step
    while timestamp <= end:
        bad = round(error_ratio * 10_000)
        samples.append(AvailabilitySample(timestamp, 10_000, 10_000 - bad))
        timestamp += step
    return samples


class TestAvailabilitySample(unittest.TestCase):
    def test_valid_sample(self) -> None:
        sample = AvailabilitySample(1.5, 10, 9)
        self.assertEqual((sample.timestamp, sample.total, sample.good), (1.5, 10, 9))

    def test_good_above_total_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AvailabilitySample(0.0, 5, 6)

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AvailabilitySample(0.0, -1, 0)
        with self.assertRaises(ValueError):
            AvailabilitySample(0.0, 1, -1)

    def test_wrong_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            AvailabilitySample(0.0, 1.5, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            AvailabilitySample(0.0, True, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            AvailabilitySample("0", 1, 1)  # type: ignore[arg-type]

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                AvailabilitySample(bad, 1, 1)


class TestBurnWindow(unittest.TestCase):
    def test_default_windows_are_valid_pairs(self) -> None:
        self.assertEqual(
            [w.name for w in DEFAULT_WINDOWS],
            ["page-1h", "page-6h", "ticket-1d", "ticket-3d"],
        )
        for window in DEFAULT_WINDOWS:
            self.assertGreater(window.long_window_s, window.short_window_s)

    def test_invalid_windows_rejected(self) -> None:
        cases = [
            ("", 3600, 300, 1.0, "page"),
            ("w", 300, 300, 1.0, "page"),
            ("w", 3600, 0, 1.0, "page"),
            ("w", 3600, 300, 0.0, "page"),
            ("w", 3600, 300, 1.0, "urgent"),
            ("w", math.inf, 300, 1.0, "page"),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                BurnWindow(*args)

    def test_non_numeric_threshold_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BurnWindow("w", 3600, 300, "2", "page")  # type: ignore[arg-type]


class TestBurnRate(unittest.TestCase):
    def test_budget_exactly_spent_is_one(self) -> None:
        samples = [AvailabilitySample(10.0, 1000, 999)]
        self.assertEqual(burn_rate(samples, 0.999, 60, 10.0), 1.0)

    def test_aggregates_counts_not_ratios(self) -> None:
        samples = [
            AvailabilitySample(1.0, 100, 90),
            AvailabilitySample(2.0, 900, 900),
        ]
        # 10 errors out of 1000 requests against a 1% budget.
        self.assertEqual(burn_rate(samples, 0.99, 10, 2.0), 1.0)

    def test_window_bounds_exclude_start_include_end(self) -> None:
        samples = [
            AvailabilitySample(0.0, 10, 0),
            AvailabilitySample(5.0, 10, 9),
            AvailabilitySample(11.0, 10, 0),
        ]
        self.assertEqual(burn_rate(samples, 0.9, 10, 10.0), 1.0)

    def test_empty_window_is_zero(self) -> None:
        self.assertEqual(burn_rate([], 0.999, 60, 0.0), 0.0)
        self.assertEqual(burn_rate([AvailabilitySample(1.0, 0, 0)], 0.999, 60, 1.0), 0.0)

    def test_total_outage(self) -> None:
        samples = [AvailabilitySample(1.0, 50, 0)]
        self.assertEqual(burn_rate(samples, 0.999, 60, 1.0), 1000.0)

    def test_invalid_arguments(self) -> None:
        samples = [AvailabilitySample(1.0, 1, 1)]
        for objective in (0.0, 1.0, 1.5, -0.1, math.nan):
            with self.subTest(objective=objective), self.assertRaises(ValueError):
                burn_rate(samples, objective, 60, 1.0)
        with self.assertRaises(ValueError):
            burn_rate(samples, 0.99, 0, 1.0)
        with self.assertRaises(ValueError):
            burn_rate(samples, 0.99, 60, math.inf)
        with self.assertRaises(TypeError):
            burn_rate(samples, "0.99", 60, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            burn_rate([(1.0, 1, 1)], 0.99, 60, 1.0)  # type: ignore[list-item]


class TestEvaluateBurnRates(unittest.TestCase):
    def test_healthy_public_repo_service_does_not_fire(self) -> None:
        samples = steady(0.0005, start=NOW - 72 * HOUR, end=NOW)
        report = evaluate_burn_rates(samples, 0.999)
        self.assertEqual(report.now, NOW)
        self.assertEqual(report.firing, ())
        self.assertIsNone(report.severity)
        for result in report.results:
            self.assertEqual(result.long_burn_rate, 0.5)
            self.assertEqual(result.short_burn_rate, 0.5)

    def test_fast_burn_pages(self) -> None:
        samples = steady(0.0005, start=NOW - 72 * HOUR, end=NOW - HOUR)
        samples += steady(0.02, start=NOW - HOUR, end=NOW)
        report = evaluate_burn_rates(samples, 0.999, now=NOW)
        by_name = {result.window.name: result for result in report.results}
        self.assertTrue(by_name["page-1h"].firing)
        self.assertEqual(by_name["page-1h"].long_burn_rate, 20.0)
        self.assertEqual(by_name["page-1h"].short_burn_rate, 20.0)
        self.assertEqual(report.severity, "page")

    def test_recovered_burn_does_not_fire(self) -> None:
        # Heavy errors 50-10 minutes ago, clean in the last 10 minutes: the
        # long window still burns but the short window shows recovery.
        samples = steady(0.0, start=NOW - 72 * HOUR, end=NOW - 50 * 60)
        samples += steady(0.05, start=NOW - 50 * 60, end=NOW - 10 * 60)
        samples += steady(0.0, start=NOW - 10 * 60, end=NOW)
        report = evaluate_burn_rates(samples, 0.999, now=NOW)
        page = report.results[0]
        self.assertGreaterEqual(page.long_burn_rate, page.window.threshold)
        self.assertEqual(page.short_burn_rate, 0.0)
        self.assertFalse(page.firing)

    def test_slow_burn_opens_ticket_only(self) -> None:
        samples = steady(0.004, start=NOW - 72 * HOUR, end=NOW)
        report = evaluate_burn_rates(samples, 0.999, now=NOW)
        self.assertEqual(
            [result.window.name for result in report.firing],
            ["ticket-1d", "ticket-3d"],
        )
        self.assertEqual(report.severity, "ticket")

    def test_custom_windows_for_private_repo_service(self) -> None:
        window = BurnWindow("private-repo-fast", 600, 60, 1.0, "page")
        samples = [
            AvailabilitySample(30.0, 100, 100),
            AvailabilitySample(590.0, 100, 90),
            AvailabilitySample(600.0, 100, 90),
        ]
        report = evaluate_burn_rates(samples, 0.95, windows=[window])
        (result,) = report.results
        self.assertAlmostEqual(result.long_burn_rate, 20 / 300 / 0.05, places=6)
        self.assertEqual(result.short_burn_rate, 2.0)
        self.assertTrue(result.firing)

    def test_future_samples_ignored(self) -> None:
        samples = [AvailabilitySample(10.0, 10, 10), AvailabilitySample(20.0, 10, 0)]
        report = evaluate_burn_rates(samples, 0.99, now=10.0)
        self.assertTrue(all(r.long_burn_rate == 0.0 for r in report.results))

    def test_empty_samples(self) -> None:
        report = evaluate_burn_rates([], 0.999)
        self.assertEqual(report.now, 0.0)
        self.assertEqual(len(report.results), len(DEFAULT_WINDOWS))
        self.assertIsNone(report.severity)

    def test_accepts_generator_and_is_deterministic(self) -> None:
        samples = steady(0.01, start=0.0, end=4 * HOUR, step=300.0)
        first = evaluate_burn_rates(iter(samples), 0.99).to_dict()
        second = evaluate_burn_rates(list(reversed(samples)), 0.99).to_dict()
        self.assertEqual(first, second)
        self.assertEqual(first["objective"], 0.99)
        self.assertEqual(first["results"][0]["name"], "page-1h")
        self.assertEqual(first["results"][0]["long_burn_rate"], 1.0)

    def test_invalid_windows_argument(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_burn_rates([], 0.999, windows=[])
        duplicate = DEFAULT_WINDOWS[0]
        with self.assertRaises(ValueError):
            evaluate_burn_rates([], 0.999, windows=[duplicate, duplicate])
        with self.assertRaises(TypeError):
            evaluate_burn_rates([], 0.999, windows=["page-1h"])  # type: ignore[list-item]

    def test_invalid_objective_and_now(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_burn_rates([], 1.0)
        with self.assertRaises(ValueError):
            evaluate_burn_rates([], 0.99, now=math.nan)


if __name__ == "__main__":
    unittest.main()
