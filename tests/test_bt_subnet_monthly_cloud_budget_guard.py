import unittest
from decimal import Decimal

from repo_ready.bt_subnet_monthly_cloud_budget_guard import (
    BREACHED,
    DEFAULT_TIERS,
    AlertTier,
    project_monthly_spend,
    render_budget_markdown,
)


class TestProjection(unittest.TestCase):
    def test_linear_projection_in_thirty_day_month(self) -> None:
        result = project_monthly_spend(2026, 4, ["10", "20", "30"], "1000")
        self.assertEqual(result.days_elapsed, 3)
        self.assertEqual(result.days_in_month, 30)
        self.assertEqual(result.spend_to_date, Decimal("60.00"))
        self.assertEqual(result.daily_run_rate, Decimal("20.00"))
        self.assertEqual(result.projected_spend, Decimal("600.00"))
        self.assertEqual(result.projected_utilization, Decimal("0.6000"))
        self.assertEqual(result.remaining_budget, Decimal("940.00"))
        self.assertEqual(result.daily_allowance, Decimal("34.81"))
        self.assertEqual(result.status, "ok")
        self.assertFalse(result.breached)

    def test_leap_year_february_has_29_days(self) -> None:
        result = project_monthly_spend(2028, 2, [Decimal("1")], 100)
        self.assertEqual(result.days_in_month, 29)
        self.assertEqual(result.projected_spend, Decimal("29.00"))

    def test_non_leap_february_has_28_days(self) -> None:
        result = project_monthly_spend(2026, 2, [1], 100)
        self.assertEqual(result.days_in_month, 28)

    def test_results_are_deterministic(self) -> None:
        args = (2026, 12, ["12.345", "7.5", "0"], "500")
        self.assertEqual(project_monthly_spend(*args), project_monthly_spend(*args))

    def test_rounding_is_half_up(self) -> None:
        result = project_monthly_spend(2026, 1, ["0.005"], "100")
        self.assertEqual(result.spend_to_date, Decimal("0.01"))

    def test_last_day_has_no_daily_allowance(self) -> None:
        result = project_monthly_spend(2026, 4, ["1"] * 30, "100")
        self.assertIsNone(result.daily_allowance)
        self.assertEqual(result.projected_spend, Decimal("30.00"))

    def test_zero_spend_is_ok(self) -> None:
        result = project_monthly_spend(2026, 6, [0, 0], "50")
        self.assertEqual(result.projected_spend, Decimal("0.00"))
        self.assertEqual(result.status, "ok")


class TestAlertTiers(unittest.TestCase):
    def status_for(self, per_day: str) -> str:
        # 30-day month with ceiling 300: projected utilization == per_day / 10.
        return project_monthly_spend(2026, 9, [per_day], "300").status

    def test_default_tier_boundaries(self) -> None:
        self.assertEqual(self.status_for("7.49"), "ok")
        self.assertEqual(self.status_for("7.5"), "watch")
        self.assertEqual(self.status_for("8.99"), "watch")
        self.assertEqual(self.status_for("9"), "warning")
        self.assertEqual(self.status_for("10"), "critical")
        self.assertEqual(self.status_for("25"), "critical")

    def test_spend_above_ceiling_is_breached(self) -> None:
        result = project_monthly_spend(2026, 9, ["150", "151"], "300")
        self.assertEqual(result.status, BREACHED)
        self.assertTrue(result.breached)
        self.assertEqual(result.remaining_budget, Decimal("-1.00"))
        self.assertEqual(result.daily_allowance, Decimal("0.00"))

    def test_spend_exactly_at_ceiling_is_not_breached(self) -> None:
        result = project_monthly_spend(2026, 9, ["300"], "300")
        self.assertEqual(result.status, "critical")
        self.assertEqual(result.daily_allowance, Decimal("0.00"))

    def test_custom_tiers(self) -> None:
        tiers = (AlertTier("green", Decimal("0")), AlertTier("red", Decimal("0.5")))
        self.assertEqual(project_monthly_spend(2026, 9, ["4"], "300", tiers).status, "green")
        self.assertEqual(project_monthly_spend(2026, 9, ["5"], "300", tiers).status, "red")

    def test_default_tiers_are_ordered(self) -> None:
        thresholds = [tier.threshold for tier in DEFAULT_TIERS]
        self.assertEqual(thresholds, sorted(thresholds))


class TestInvalidInput(unittest.TestCase):
    def test_rejects_float_amounts(self) -> None:
        with self.assertRaises(TypeError):
            project_monthly_spend(2026, 1, [1.5], "100")
        with self.assertRaises(TypeError):
            project_monthly_spend(2026, 1, ["1"], 100.0)

    def test_rejects_bool_values(self) -> None:
        with self.assertRaises(TypeError):
            project_monthly_spend(2026, 1, [True], "100")
        with self.assertRaises(TypeError):
            project_monthly_spend(True, 1, ["1"], "100")

    def test_rejects_non_numeric_and_non_finite(self) -> None:
        for bad in ("abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                project_monthly_spend(2026, 1, [bad], "100")

    def test_rejects_negative_spend(self) -> None:
        with self.assertRaises(ValueError):
            project_monthly_spend(2026, 1, ["-1"], "100")

    def test_rejects_non_positive_ceiling(self) -> None:
        for bad in ("0", "-5"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                project_monthly_spend(2026, 1, ["1"], bad)

    def test_rejects_empty_and_overlong_spend(self) -> None:
        with self.assertRaises(ValueError):
            project_monthly_spend(2026, 1, [], "100")
        with self.assertRaises(ValueError):
            project_monthly_spend(2026, 4, ["1"] * 31, "100")

    def test_rejects_string_as_spend_sequence(self) -> None:
        with self.assertRaises(TypeError):
            project_monthly_spend(2026, 1, "123", "100")

    def test_rejects_invalid_calendar_values(self) -> None:
        for year, month in ((2026, 0), (2026, 13), (0, 1), (10000, 1)):
            with self.subTest(year=year, month=month), self.assertRaises(ValueError):
                project_monthly_spend(year, month, ["1"], "100")
        with self.assertRaises(TypeError):
            project_monthly_spend(2026, "1", ["1"], "100")

    def test_rejects_invalid_tiers(self) -> None:
        zero = AlertTier("a", Decimal("0"))
        cases = (
            (),
            (AlertTier("a", Decimal("0.1")),),
            (zero, AlertTier("a", Decimal("0.5"))),
            (zero, AlertTier("b", Decimal("0.5")), AlertTier("c", Decimal("0.5"))),
        )
        for tiers in cases:
            with self.subTest(tiers=tiers), self.assertRaises(ValueError):
                project_monthly_spend(2026, 1, ["1"], "100", tiers)
        with self.assertRaises(TypeError):
            project_monthly_spend(2026, 1, ["1"], "100", ("ok",))

    def test_rejects_invalid_tier_definitions(self) -> None:
        with self.assertRaises(ValueError):
            AlertTier("", Decimal("0"))
        with self.assertRaises(ValueError):
            AlertTier(BREACHED, Decimal("0"))
        with self.assertRaises(ValueError):
            AlertTier("x", Decimal("-0.1"))
        with self.assertRaises(TypeError):
            AlertTier("x", 0.5)


class TestRender(unittest.TestCase):
    def test_markdown_summary(self) -> None:
        result = project_monthly_spend(2026, 4, ["10", "20", "30"], "1000")
        text = render_budget_markdown(result)
        self.assertIn("## Monthly infrastructure budget: 2026-04", text)
        self.assertIn("- Status: **ok**", text)
        self.assertIn("- Projected month-end spend: 600.00 (60.00% of ceiling)", text)
        self.assertIn("- Daily allowance for remaining days: 34.81", text)
        self.assertTrue(text.endswith("The Ormas team\n"))

    def test_markdown_without_allowance(self) -> None:
        result = project_monthly_spend(2026, 2, ["1"] * 28, "10")
        text = render_budget_markdown(result)
        self.assertIn("- Status: **breached**", text)
        self.assertIn("- Daily allowance for remaining days: n/a", text)


if __name__ == "__main__":
    unittest.main()
