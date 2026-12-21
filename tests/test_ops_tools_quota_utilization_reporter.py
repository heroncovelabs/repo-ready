"""Tests for the per-tenant quota utilization reporter."""

from __future__ import annotations

import json
import unittest
from datetime import date, datetime

from repo_ready.ops_tools_quota_utilization_reporter import (
    MAX_VALUE,
    QuotaRow,
    render_markdown,
    report_quota_utilization,
)

PUBLIC = "public repo"
PRIVATE = "private repo"


def _quotas() -> dict[str, dict[str, int]]:
    return {PUBLIC: {"daily": 100, "monthly": 250}, PRIVATE: {"daily": 10, "monthly": 1000}}


def _record(tenant: object = PUBLIC, day: object = "2026-03-01", units: object = 1) -> dict[str, object]:
    return {"tenant": tenant, "date": day, "units": units}


def _summary(report) -> list[tuple[str, str, str, int, float, bool]]:
    return [(r.tenant, r.period, r.window, r.used, r.percent_used, r.breached) for r in report.rows]


class AggregationTests(unittest.TestCase):
    def test_totals_days_and_months_per_tenant_in_stable_order(self) -> None:
        usage = [
            _record(PUBLIC, "2026-04-01", 5),
            _record(PUBLIC, "2026-03-02", 100),
            _record(PRIVATE, "2026-03-01", 11),
            _record(PUBLIC, date(2026, 3, 1), 90),
            _record(PUBLIC, "2026-03-01", 70),
        ]
        report = report_quota_utilization(usage, _quotas())
        self.assertEqual(
            _summary(report),
            [
                (PRIVATE, "daily", "2026-03-01", 11, 110.0, True),
                (PRIVATE, "monthly", "2026-03", 11, 1.1, False),
                (PUBLIC, "daily", "2026-03-01", 160, 160.0, True),
                (PUBLIC, "daily", "2026-03-02", 100, 100.0, False),
                (PUBLIC, "daily", "2026-04-01", 5, 5.0, False),
                (PUBLIC, "monthly", "2026-03", 260, 104.0, True),
                (PUBLIC, "monthly", "2026-04", 5, 2.0, False),
            ],
        )
        self.assertFalse(report.ok)
        self.assertEqual([r.window for r in report.breaches], ["2026-03-01", "2026-03-01", "2026-03"])
        reordered = dict(reversed(list(_quotas().items())))
        self.assertEqual(report_quota_utilization(reversed(usage), reordered), report)

    def test_same_month_of_different_years_stays_separate(self) -> None:
        usage = [_record(day="2025-03-01", units=200), _record(day="2026-03-01", units=200)]
        report = report_quota_utilization(usage, _quotas())
        monthly = [(r.window, r.used) for r in report.rows if r.period == "monthly"]
        self.assertEqual(monthly, [("2025-03", 200), ("2026-03", 200)])

    def test_accepts_generator_and_zero_units(self) -> None:
        report = report_quota_utilization((_record(units=0) for _ in range(2)), _quotas())
        self.assertEqual([(r.used, r.percent_used) for r in report.rows], [(0, 0.0), (0, 0.0)])
        self.assertEqual(report.idle_tenants, (PRIVATE,))
        self.assertTrue(report.ok)

    def test_no_usage(self) -> None:
        report = report_quota_utilization([], _quotas())
        self.assertEqual(report.rows, ())
        self.assertEqual(report.idle_tenants, (PRIVATE, PUBLIC))
        self.assertTrue(report.ok)


class PercentAndBreachTests(unittest.TestCase):
    def test_percent_rounds_half_up(self) -> None:
        cases = [(1, 3, 33.33), (2, 3, 66.67), (1, 800, 0.13), (1, 20_000, 0.01)]
        for used, limit, expected in cases:
            with self.subTest(used=used, limit=limit):
                row = QuotaRow(PUBLIC, "daily", "2026-03-01", used, limit)
                self.assertEqual(row.percent_used, expected)

    def test_breach_uses_exact_integers_not_rounded_percent(self) -> None:
        row = QuotaRow(PUBLIC, "daily", "2026-03-01", 1_000_001, 1_000_000)
        self.assertEqual(row.percent_used, 100.0)
        self.assertTrue(row.breached)


class ValidationTests(unittest.TestCase):
    def test_wrong_types(self) -> None:
        cases = {
            "usage mapping": (_record(), _quotas()),
            "usage string": ("usage", _quotas()),
            "usage none": (None, _quotas()),
            "record": ([["a"]], _quotas()),
            "quotas": ([], []),
            "quota entry": ([], {PUBLIC: 5}),
            "quota tenant": ([], {1: {"daily": 1, "monthly": 1}}),
            "float limit": ([], {PUBLIC: {"daily": 1.5, "monthly": 1}}),
            "record tenant": ([_record(tenant=None)], _quotas()),
            "bool units": ([_record(units=True)], _quotas()),
            "string units": ([_record(units="1")], _quotas()),
            "datetime": ([_record(day=datetime(2026, 3, 1))], _quotas()),
            "int date": ([_record(day=20260301)], _quotas()),
        }
        for label, (usage, quotas) in cases.items():
            with self.subTest(label):
                with self.assertRaises(TypeError):
                    report_quota_utilization(usage, quotas)

    def test_wrong_values(self) -> None:
        missing = _record()
        del missing["units"]
        cases = {
            "zero limit": ([], {PUBLIC: {"daily": 0, "monthly": 1}}),
            "huge limit": ([], {PUBLIC: {"daily": 1, "monthly": MAX_VALUE + 1}}),
            "missing period": ([], {PUBLIC: {"daily": 1}}),
            "unknown period": ([], {PUBLIC: {"daily": 1, "monthly": 1, "weekly": 1}}),
            "missing field": ([missing], _quotas()),
            "unknown field": ([{**_record(), "extra": 1}], _quotas()),
            "negative units": ([_record(units=-1)], _quotas()),
            "unknown tenant": ([_record(tenant="Graded")], _quotas()),
            "empty tenant": ([_record(tenant="")], _quotas()),
            "padded tenant": ([], {" public repo": {"daily": 1, "monthly": 1}}),
            "newline tenant": ([], {"public\nrepo": {"daily": 1, "monthly": 1}}),
            "compact date": ([_record(day="20260301")], _quotas()),
            "impossible date": ([_record(day="2026-02-29")], _quotas()),
        }
        for label, (usage, quotas) in cases.items():
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    report_quota_utilization(usage, quotas)


class OutputTests(unittest.TestCase):
    def test_to_dict_is_json_serializable(self) -> None:
        report = report_quota_utilization([_record(PRIVATE, units=20)], _quotas())
        data = json.loads(json.dumps(report.to_dict()))
        self.assertFalse(data["ok"])
        self.assertEqual(data["breach_count"], 1)
        self.assertEqual(data["idle_tenants"], [PUBLIC])
        self.assertEqual(
            data["rows"][0],
            {
                "tenant": PRIVATE,
                "period": "daily",
                "window": "2026-03-01",
                "used": 20,
                "limit": 10,
                "percent_used": 200.0,
                "breached": True,
            },
        )

    def test_markdown_lists_rows_idle_tenants_and_signature(self) -> None:
        text = render_markdown(report_quota_utilization([_record(PRIVATE, units=20)], _quotas()))
        self.assertIn("Breaches: 1", text)
        self.assertIn("| private repo | daily | 2026-03-01 | 20 | 10 | 200.00% | yes |", text)
        self.assertIn("| private repo | monthly | 2026-03 | 20 | 1000 | 2.00% | no |", text)
        self.assertIn("Tenants with no usage: public repo", text)
        self.assertTrue(text.endswith("\nThe Ormas team\n"))

    def test_markdown_escapes_pipes_and_handles_empty_report(self) -> None:
        quotas = {"Graded|repo": {"daily": 1, "monthly": 1}}
        used = render_markdown(report_quota_utilization([_record("Graded|repo")], quotas))
        self.assertIn("| Graded\\|repo | daily |", used)
        idle = render_markdown(report_quota_utilization([], quotas))
        self.assertIn("No usage recorded.", idle)
        self.assertIn("Graded\\|repo", idle)


if __name__ == "__main__":
    unittest.main()
