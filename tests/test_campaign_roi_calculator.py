import unittest
from decimal import Decimal

from repo_ready.campaign_roi_calculator import (
    CampaignMetrics,
    RoiSummary,
    calculate_campaign_roi,
    render_roi_markdown,
)


def metrics(**overrides: object) -> CampaignMetrics:
    values: dict[str, object] = {
        "outcomes_attempted": 10,
        "outcomes_accepted": 8,
        "merged_without_repair": 6,
        "settled_spend": "1200",
        "baseline_hours_per_outcome": "10",
        "review_hours_per_outcome": "1",
        "hourly_rate": "100",
        "repair_hours_per_outcome": "2",
    }
    values.update(overrides)
    return CampaignMetrics(**values)


class TestCampaignMetrics(unittest.TestCase):
    def test_normalizes_decimal_fields(self) -> None:
        m = metrics(settled_spend=1200, hourly_rate=Decimal("99.50"))
        self.assertEqual(m.settled_spend, Decimal("1200"))
        self.assertIsInstance(m.settled_spend, Decimal)
        self.assertEqual(m.baseline_hours_per_outcome, Decimal("10"))
        self.assertEqual(m.hourly_rate, Decimal("99.50"))

    def test_repair_hours_default_to_zero(self) -> None:
        m = CampaignMetrics(1, 1, 1, "0", "1", "0", "1")
        self.assertEqual(m.repair_hours_per_outcome, Decimal("0"))

    def test_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(TypeError):
            metrics(settled_spend=1200.0)
        with self.assertRaises(TypeError):
            metrics(hourly_rate=True)
        with self.assertRaises(TypeError):
            metrics(outcomes_attempted=10.0)
        with self.assertRaises(TypeError):
            metrics(merged_without_repair=False)

    def test_rejects_invalid_decimals(self) -> None:
        for bad in ("abc", "NaN", "Infinity", "-1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                metrics(settled_spend=bad)

    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            metrics(outcomes_attempted=-1)

    def test_rejects_inconsistent_counts(self) -> None:
        with self.assertRaises(ValueError):
            metrics(outcomes_attempted=5, outcomes_accepted=6)
        with self.assertRaises(ValueError):
            metrics(outcomes_accepted=4, merged_without_repair=5)


class TestCalculateCampaignRoi(unittest.TestCase):
    def test_happy_path(self) -> None:
        summary = calculate_campaign_roi(metrics())
        self.assertIsInstance(summary, RoiSummary)
        self.assertEqual(summary.outcomes_attempted, 10)
        self.assertEqual(summary.outcomes_accepted, 8)
        self.assertEqual(summary.merged_without_repair, 6)
        self.assertEqual(summary.acceptance_rate, Decimal("0.8000"))
        self.assertEqual(summary.merged_without_repair_rate, Decimal("0.7500"))
        self.assertEqual(summary.baseline_hours, Decimal("80.00"))
        self.assertEqual(summary.campaign_hours, Decimal("12.00"))
        self.assertEqual(summary.hours_saved, Decimal("68.00"))
        self.assertEqual(summary.baseline_cost, Decimal("8000.00"))
        self.assertEqual(summary.total_settled_spend, Decimal("1200.00"))
        self.assertEqual(summary.campaign_cost, Decimal("2400.00"))
        self.assertEqual(summary.net_savings, Decimal("5600.00"))
        self.assertEqual(summary.cost_per_accepted_outcome, Decimal("150.00"))
        self.assertEqual(summary.baseline_cost_per_outcome, Decimal("1000.00"))
        self.assertEqual(summary.roi, Decimal("2.3333"))

    def test_all_merged_without_repair_skips_repair_hours(self) -> None:
        summary = calculate_campaign_roi(metrics(merged_without_repair=8))
        self.assertEqual(summary.merged_without_repair_rate, Decimal("1.0000"))
        self.assertEqual(summary.campaign_hours, Decimal("8.00"))
        self.assertEqual(summary.hours_saved, Decimal("72.00"))

    def test_negative_roi_when_campaign_costs_more(self) -> None:
        summary = calculate_campaign_roi(metrics(
            outcomes_attempted=2, outcomes_accepted=2, merged_without_repair=2,
            settled_spend="1000", baseline_hours_per_outcome="1",
            review_hours_per_outcome="0", hourly_rate="50",
        ))
        self.assertEqual(summary.baseline_cost, Decimal("100.00"))
        self.assertEqual(summary.net_savings, Decimal("-900.00"))
        self.assertEqual(summary.roi, Decimal("-0.9000"))

    def test_negative_hours_saved_when_review_exceeds_baseline(self) -> None:
        summary = calculate_campaign_roi(metrics(review_hours_per_outcome="12"))
        self.assertEqual(summary.hours_saved, Decimal("-20.00"))

    def test_rounds_half_up_to_cents(self) -> None:
        summary = calculate_campaign_roi(metrics(
            outcomes_attempted=2, outcomes_accepted=2, merged_without_repair=2,
            settled_spend="0.05",
        ))
        self.assertEqual(summary.cost_per_accepted_outcome, Decimal("0.03"))
        summary = calculate_campaign_roi(metrics(
            outcomes_attempted=3, outcomes_accepted=3, merged_without_repair=1,
            settled_spend="100",
        ))
        self.assertEqual(summary.cost_per_accepted_outcome, Decimal("33.33"))
        self.assertEqual(summary.merged_without_repair_rate, Decimal("0.3333"))

    def test_fractional_inputs_are_exact(self) -> None:
        summary = calculate_campaign_roi(metrics(
            outcomes_attempted=3, outcomes_accepted=3, merged_without_repair=3,
            settled_spend="0.30", baseline_hours_per_outcome="0.1",
            review_hours_per_outcome="0", hourly_rate="1",
        ))
        self.assertEqual(summary.baseline_hours, Decimal("0.30"))
        self.assertEqual(summary.net_savings, Decimal("0.00"))
        self.assertEqual(summary.roi, Decimal("0.0000"))

    def test_no_accepted_outcomes(self) -> None:
        summary = calculate_campaign_roi(metrics(
            outcomes_accepted=0, merged_without_repair=0, settled_spend="500",
        ))
        self.assertEqual(summary.acceptance_rate, Decimal("0.0000"))
        self.assertIsNone(summary.merged_without_repair_rate)
        self.assertIsNone(summary.cost_per_accepted_outcome)
        self.assertEqual(summary.hours_saved, Decimal("0.00"))
        self.assertEqual(summary.net_savings, Decimal("-500.00"))
        self.assertEqual(summary.roi, Decimal("-1.0000"))

    def test_empty_campaign_has_no_rates(self) -> None:
        summary = calculate_campaign_roi(CampaignMetrics(0, 0, 0, "0", "0", "0", "0"))
        self.assertIsNone(summary.acceptance_rate)
        self.assertIsNone(summary.merged_without_repair_rate)
        self.assertIsNone(summary.cost_per_accepted_outcome)
        self.assertIsNone(summary.roi)
        self.assertEqual(summary.campaign_cost, Decimal("0.00"))

    def test_deterministic(self) -> None:
        self.assertEqual(calculate_campaign_roi(metrics()), calculate_campaign_roi(metrics()))

    def test_to_dict_renders_decimals_as_strings(self) -> None:
        data = calculate_campaign_roi(metrics()).to_dict()
        self.assertEqual(data["outcomes_accepted"], 8)
        self.assertEqual(data["total_settled_spend"], "1200.00")
        self.assertEqual(data["roi"], "2.3333")
        empty = calculate_campaign_roi(CampaignMetrics(0, 0, 0, "0", "0", "0", "0")).to_dict()
        self.assertIsNone(empty["roi"])


class TestRenderRoiMarkdown(unittest.TestCase):
    def test_renders_table(self) -> None:
        text = render_roi_markdown(calculate_campaign_roi(metrics()))
        self.assertTrue(text.startswith("# Campaign ROI\n\n| Metric | Value |\n| --- | --- |\n"))
        self.assertTrue(text.endswith("\n"))
        self.assertIn("| Merged-without-repair rate | 75.00% |", text)
        self.assertIn("| Engineering hours saved | 68.00 |", text)
        self.assertIn("| Baseline manual cost | 8,000.00 |", text)
        self.assertIn("| Total settled spend | 1,200.00 |", text)
        self.assertIn("| Cost per accepted outcome | 150.00 |", text)
        self.assertIn("| ROI | 233.33% |", text)

    def test_renders_missing_values_as_na(self) -> None:
        text = render_roi_markdown(
            calculate_campaign_roi(CampaignMetrics(0, 0, 0, "0", "0", "0", "0"))
        )
        self.assertIn("| Acceptance rate | n/a |", text)
        self.assertIn("| Cost per accepted outcome | n/a |", text)
        self.assertIn("| ROI | n/a |", text)

    def test_renders_negative_values(self) -> None:
        text = render_roi_markdown(calculate_campaign_roi(metrics(
            outcomes_accepted=0, merged_without_repair=0, settled_spend="1500",
        )))
        self.assertIn("| Net savings | -1,500.00 |", text)
        self.assertIn("| ROI | -100.00% |", text)

    def test_deterministic(self) -> None:
        summary = calculate_campaign_roi(metrics())
        self.assertEqual(render_roi_markdown(summary), render_roi_markdown(summary))


if __name__ == "__main__":
    unittest.main()
