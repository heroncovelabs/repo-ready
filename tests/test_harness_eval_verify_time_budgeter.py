import math
import unittest

from repo_ready.harness_eval_verify_time_budgeter import (
    STATUS_CAPPED,
    STATUS_INSUFFICIENT,
    STATUS_OK,
    BudgetReport,
    budget_verify_times,
    render_budget_markdown,
)


def _samples(profile: str, walls: list[float]) -> list[dict[str, object]]:
    return [{"profile": profile, "wall_s": wall} for wall in walls]


class TestDistribution(unittest.TestCase):
    def test_percentiles_and_max(self) -> None:
        report = budget_verify_times(_samples("public repo", [10, 20, 30, 40, 50]))
        (budget,) = report.profiles
        self.assertEqual(budget.profile, "public repo")
        self.assertEqual(budget.samples, 5)
        self.assertAlmostEqual(budget.p50_s, 30.0)
        self.assertAlmostEqual(budget.p95_s, 48.0)
        self.assertAlmostEqual(budget.p99_s, 49.6)
        self.assertEqual(budget.max_s, 50.0)
        self.assertEqual(budget.timeouts, 0)
        self.assertEqual(budget.timeout_rate, 0.0)

    def test_profiles_sorted_and_counted(self) -> None:
        samples = _samples("public repo", [1] * 5) + _samples("private repo", [2] * 5)
        report = budget_verify_times(samples)
        self.assertEqual(
            [b.profile for b in report.profiles], ["private repo", "public repo"]
        )
        self.assertEqual(report.sample_count, 10)
        self.assertEqual(report.skipped_samples, 0)

    def test_order_independent(self) -> None:
        samples = _samples("public repo", [5, 90, 12, 33, 71]) + _samples(
            "private repo", [400, 120, 260, 180, 300]
        )
        self.assertEqual(
            budget_verify_times(samples), budget_verify_times(list(reversed(samples)))
        )

    def test_profile_whitespace_is_trimmed(self) -> None:
        report = budget_verify_times(_samples("  public repo ", [1] * 5))
        self.assertEqual(report.profiles[0].profile, "public repo")

    def test_empty_input(self) -> None:
        report = budget_verify_times([])
        self.assertEqual(report, BudgetReport(profiles=(), sample_count=0, skipped_samples=0))


class TestRecommendation(unittest.TestCase):
    def test_scaled_p99_rounded_up_to_step(self) -> None:
        (budget,) = budget_verify_times(
            _samples("public repo", [100, 110, 120, 130, 140])
        ).profiles
        # p99 = 139.6, * 1.5 = 209.4, rounded up to a 30 s step = 210.
        self.assertEqual(budget.recommended_timeout_s, 210.0)
        self.assertEqual(budget.status, STATUS_OK)

    def test_floor_applies_to_fast_profiles(self) -> None:
        (budget,) = budget_verify_times(_samples("public repo", [1, 2, 3, 4, 5])).profiles
        self.assertEqual(budget.recommended_timeout_s, 60.0)
        self.assertEqual(budget.status, STATUS_OK)

    def test_ceiling_caps_slow_profiles(self) -> None:
        (budget,) = budget_verify_times(
            _samples("private repo", [3000] * 5)
        ).profiles
        self.assertEqual(budget.recommended_timeout_s, 3600.0)
        self.assertEqual(budget.status, STATUS_CAPPED)

    def test_insufficient_samples_use_ceiling(self) -> None:
        (budget,) = budget_verify_times(
            _samples("private repo", [10, 20]), ceiling_s=900
        ).profiles
        self.assertEqual(budget.recommended_timeout_s, 900.0)
        self.assertEqual(budget.status, STATUS_INSUFFICIENT)
        self.assertEqual(budget.samples, 2)

    def test_recommendation_covers_slowest_run(self) -> None:
        (budget,) = budget_verify_times(
            _samples("public repo", [10, 10, 10, 10, 1000]),
            safety_factor=1.0,
            step_s=1,
        ).profiles
        self.assertGreaterEqual(budget.recommended_timeout_s, budget.max_s)

    def test_timeouts_raise_budget_above_max(self) -> None:
        samples = _samples("public repo", [100, 100, 100, 100]) + [
            {"profile": "public repo", "wall_s": 200, "timed_out": True}
        ]
        (budget,) = budget_verify_times(samples, step_s=1).profiles
        self.assertEqual(budget.timeouts, 1)
        self.assertAlmostEqual(budget.timeout_rate, 0.2)
        self.assertEqual(budget.recommended_timeout_s, 300.0)

    def test_custom_options(self) -> None:
        (budget,) = budget_verify_times(
            _samples("public repo", [40, 40, 40]),
            safety_factor=2.0,
            min_samples=3,
            floor_s=10,
            ceiling_s=1000,
            step_s=25,
        ).profiles
        self.assertEqual(budget.recommended_timeout_s, 100.0)
        self.assertEqual(budget.status, STATUS_OK)


class TestInvalidInput(unittest.TestCase):
    def test_malformed_samples_are_skipped(self) -> None:
        bad = [
            "not a mapping",
            None,
            {"profile": "", "wall_s": 1},
            {"profile": "   ", "wall_s": 1},
            {"profile": 7, "wall_s": 1},
            {"wall_s": 1},
            {"profile": "public repo"},
            {"profile": "public repo", "wall_s": "12"},
            {"profile": "public repo", "wall_s": True},
            {"profile": "public repo", "wall_s": -1},
            {"profile": "public repo", "wall_s": math.nan},
            {"profile": "public repo", "wall_s": math.inf},
            {"profile": "public repo", "wall_s": 1, "timed_out": "yes"},
        ]
        report = budget_verify_times(bad + _samples("public repo", [5] * 5))
        self.assertEqual(report.skipped_samples, len(bad))
        self.assertEqual(report.sample_count, 5)

    def test_samples_must_be_sequence(self) -> None:
        for value in ("public repo", b"x", None, 3, {"profile": "public repo"}):
            with self.assertRaises(TypeError):
                budget_verify_times(value)  # type: ignore[arg-type]

    def test_option_types(self) -> None:
        with self.assertRaises(TypeError):
            budget_verify_times([], safety_factor="2")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            budget_verify_times([], min_samples=2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            budget_verify_times([], min_samples=True)
        with self.assertRaises(TypeError):
            budget_verify_times([], step_s=None)  # type: ignore[arg-type]

    def test_option_values(self) -> None:
        cases = [
            {"safety_factor": 0.9},
            {"safety_factor": math.inf},
            {"min_samples": 0},
            {"floor_s": 0},
            {"ceiling_s": -5},
            {"step_s": math.nan},
            {"floor_s": 100, "ceiling_s": 50},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                budget_verify_times([], **kwargs)  # type: ignore[arg-type]

    def test_error_messages_do_not_echo_input(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            budget_verify_times([], safety_factor=0.123456)
        self.assertNotIn("0.123456", str(ctx.exception))


class TestRenderMarkdown(unittest.TestCase):
    def test_render_table_and_signature(self) -> None:
        report = budget_verify_times(
            _samples("public repo", [10, 20, 30, 40, 50])
            + _samples("private repo", [1])
        )
        text = render_budget_markdown(report)
        self.assertTrue(text.startswith("# Graded verification time budget\n"))
        self.assertIn(
            "| private repo | 1 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 3600 "
            "| insufficient_samples |",
            text,
        )
        self.assertIn("| public repo | 5 | 0 | 30.0 | 48.0 | 49.6 | 50.0 | 90 | ok |", text)
        self.assertTrue(text.endswith("-- The Ormas team\n"))

    def test_render_empty_report(self) -> None:
        text = render_budget_markdown(budget_verify_times([]))
        self.assertIn("No valid samples were provided.", text)
        self.assertIn("The Ormas team", text)

    def test_render_rejects_other_types(self) -> None:
        with self.assertRaises(TypeError):
            render_budget_markdown({})  # type: ignore[arg-type]

    def test_render_is_deterministic(self) -> None:
        samples = _samples("public repo", [3, 1, 2, 5, 4])
        self.assertEqual(
            render_budget_markdown(budget_verify_times(samples)),
            render_budget_markdown(budget_verify_times(samples)),
        )


if __name__ == "__main__":
    unittest.main()
