import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal

from repo_ready.d28a_budget_ledger_175 import (
    BudgetLedger,
    DailyTotal,
    SpendRecord,
    TaskTotal,
    build_budget_ledger,
    format_micros,
    parse_spend_record,
    usd_to_micros,
)


def rec(task_id: str, day: str, usd: object) -> dict[str, object]:
    return {"task_id": task_id, "day": day, "usd": usd}


class TestUsdToMicros(unittest.TestCase):
    def test_exact_conversion(self) -> None:
        cases = {
            "0": 0,
            "0.000001": 1,
            "0.1": 100_000,
            "1.25": 1_250_000,
            " 2.50 ": 2_500_000,
            "1e2": 100_000_000,
            "3.140000000": 3_140_000,
            7: 7_000_000,
            Decimal("0.333333"): 333_333,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(usd_to_micros(value), expected)

    def test_large_values_stay_exact(self) -> None:
        self.assertEqual(
            usd_to_micros("12345678901234567890123.456789"),
            12345678901234567890123456789,
        )

    def test_rejects_unsupported_types(self) -> None:
        for bad in (0.1, True, None, [1], b"1"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                usd_to_micros(bad)

    def test_rejects_malformed_amounts(self) -> None:
        for bad in ("", "abc", "1.2.3", "$1", "NaN", "inf", "-0.01", -1, "0.0000001"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                usd_to_micros(bad)

    def test_error_message_mentions_precision(self) -> None:
        with self.assertRaisesRegex(ValueError, "more than 6 decimal places"):
            usd_to_micros("0.0000005")


class TestParseSpendRecord(unittest.TestCase):
    def test_normalizes_fields(self) -> None:
        record = parse_spend_record(rec(" job-1 ", " 2026-12-28 ", "0.5"))
        self.assertEqual(record, SpendRecord(task_id="job-1", day="2026-12-28", micros=500_000))

    def test_ignores_extra_keys(self) -> None:
        raw = {**rec("a", "2026-01-01", "1"), "note": "ignored"}
        self.assertEqual(parse_spend_record(raw).micros, 1_000_000)

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, "task", [("task_id", "a")]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_spend_record(bad)

    def test_missing_keys(self) -> None:
        for key in ("task_id", "day", "usd"):
            raw = rec("a", "2026-01-01", "1")
            del raw[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                parse_spend_record(raw)

    def test_invalid_task_id(self) -> None:
        for bad in ("", "   ", 3, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "task_id"):
                parse_spend_record(rec(bad, "2026-01-01", "1"))  # type: ignore[arg-type]

    def test_invalid_day(self) -> None:
        for bad in ("2026-02-30", "2026-1-5", "20261228", "2026-W52-1", "today", "", 20261228, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "day"):
                parse_spend_record(rec("a", bad, "1"))  # type: ignore[arg-type]

    def test_leap_day_accepted(self) -> None:
        self.assertEqual(parse_spend_record(rec("a", "2028-02-29", "1")).day, "2028-02-29")


class TestBuildBudgetLedger(unittest.TestCase):
    def test_empty_input(self) -> None:
        ledger = build_budget_ledger([])
        self.assertEqual(
            ledger,
            BudgetLedger(
                total_micros=0,
                record_count=0,
                task_cap_micros=None,
                daily_cap_micros=None,
                tasks=(),
                days=(),
            ),
        )
        self.assertEqual(ledger.breached_tasks, ())
        self.assertEqual(ledger.breached_days, ())

    def test_aggregates_tasks_and_days(self) -> None:
        records = [
            rec("job-b", "2026-12-02", "0.10"),
            rec("job-a", "2026-12-01", "0.20"),
            rec("job-b", "2026-12-01", "0.30"),
            rec("job-a", "2026-12-02", 1),
        ]
        ledger = build_budget_ledger(records)
        self.assertEqual(ledger.total_micros, 1_600_000)
        self.assertEqual(ledger.record_count, 4)
        self.assertEqual(
            ledger.tasks,
            (
                TaskTotal(task_id="job-a", micros=1_200_000, record_count=2, breached=False),
                TaskTotal(task_id="job-b", micros=400_000, record_count=2, breached=False),
            ),
        )
        self.assertEqual(
            ledger.days,
            (
                DailyTotal(day="2026-12-01", micros=500_000, record_count=2, breached=False),
                DailyTotal(day="2026-12-02", micros=1_100_000, record_count=2, breached=False),
            ),
        )

    def test_sums_are_exact(self) -> None:
        records = [rec("t", "2026-01-01", "0.1")] * 10
        ledger = build_budget_ledger(records)
        self.assertEqual(ledger.total_micros, 1_000_000)
        self.assertEqual(format_micros(ledger.total_micros), "$1.000000")

    def test_cap_boundaries(self) -> None:
        records = [
            rec("at-cap", "2026-01-01", "1.000000"),
            rec("over", "2026-01-02", "1.000001"),
            rec("under", "2026-01-03", "0.999999"),
        ]
        ledger = build_budget_ledger(records, task_cap_usd="1", daily_cap_usd=Decimal("1"))
        self.assertEqual(ledger.task_cap_micros, 1_000_000)
        self.assertEqual(ledger.daily_cap_micros, 1_000_000)
        self.assertEqual(ledger.breached_tasks, ("over",))
        self.assertEqual(ledger.breached_days, ("2026-01-02",))

    def test_task_and_daily_caps_are_independent(self) -> None:
        records = [rec("a", "2026-01-01", "3"), rec("b", "2026-01-01", "3")]
        ledger = build_budget_ledger(records, task_cap_usd="5", daily_cap_usd="5")
        self.assertEqual(ledger.breached_tasks, ())
        self.assertEqual(ledger.breached_days, ("2026-01-01",))
        only_task = build_budget_ledger(records, task_cap_usd="2")
        self.assertEqual(only_task.breached_tasks, ("a", "b"))
        self.assertEqual(only_task.breached_days, ())

    def test_zero_cap_flags_any_spend(self) -> None:
        records = [rec("free", "2026-01-01", "0"), rec("paid", "2026-01-01", "0.000001")]
        ledger = build_budget_ledger(records, task_cap_usd=0)
        self.assertEqual(ledger.breached_tasks, ("paid",))

    def test_order_independent(self) -> None:
        records = [
            rec("z", "2026-03-01", "1"),
            rec("a", "2026-01-01", "2"),
            rec("m", "2026-02-01", "3"),
        ]
        forward = build_budget_ledger(records, task_cap_usd="1.5")
        backward = build_budget_ledger(reversed(records), task_cap_usd="1.5")
        self.assertEqual(forward, backward)
        self.assertEqual([t.task_id for t in forward.tasks], ["a", "m", "z"])
        self.assertEqual([d.day for d in forward.days], ["2026-01-01", "2026-02-01", "2026-03-01"])

    def test_accepts_generator(self) -> None:
        records = (rec(f"t{i}", "2026-01-01", "0.5") for i in range(3))
        ledger = build_budget_ledger(records)
        self.assertEqual(ledger.total_micros, 1_500_000)
        self.assertEqual(ledger.days[0].record_count, 3)

    def test_caps_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            build_budget_ledger([], "1")  # type: ignore[misc]

    def test_invalid_caps(self) -> None:
        with self.assertRaises(ValueError):
            build_budget_ledger([], task_cap_usd="-1")
        with self.assertRaises(TypeError):
            build_budget_ledger([], daily_cap_usd=1.5)

    def test_malformed_record_reports_index(self) -> None:
        records = [rec("a", "2026-01-01", "1"), rec("b", "2026-01-01", "oops")]
        with self.assertRaisesRegex(ValueError, r"^record 1: usd amount is not a number"):
            build_budget_ledger(records)
        with self.assertRaisesRegex(TypeError, r"^record 0: spend record must be a mapping"):
            build_budget_ledger(["not a record"])
        with self.assertRaisesRegex(TypeError, r"^record 0: usd amount must be"):
            build_budget_ledger([rec("a", "2026-01-01", 0.5)])

    def test_input_records_not_mutated(self) -> None:
        raw = rec(" a ", "2026-01-01", "1")
        snapshot = dict(raw)
        build_budget_ledger([raw])
        self.assertEqual(raw, snapshot)

    def test_results_are_frozen(self) -> None:
        ledger = build_budget_ledger([rec("a", "2026-01-01", "1")])
        with self.assertRaises(FrozenInstanceError):
            ledger.total_micros = 0  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            ledger.tasks[0].breached = True  # type: ignore[misc]


class TestFormatMicros(unittest.TestCase):
    def test_formats(self) -> None:
        self.assertEqual(format_micros(0), "$0.000000")
        self.assertEqual(format_micros(1), "$0.000001")
        self.assertEqual(format_micros(12_345_678), "$12.345678")
        self.assertEqual(format_micros(-1_500_000), "-$1.500000")

    def test_rejects_non_int(self) -> None:
        for bad in (1.0, "1", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                format_micros(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
