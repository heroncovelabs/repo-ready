import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal

from repo_ready.d28a_budget_ledger_015 import (
    DailyRollup,
    LedgerSummary,
    SpendRecord,
    TaskRollup,
    build_budget_ledger,
    format_micros,
    parse_spend_record,
    usd_to_micros,
)


def rec(task_id: object, day: object, usd: object) -> dict[str, object]:
    return {"task_id": task_id, "date": day, "usd": usd}


class TestUsdToMicros(unittest.TestCase):
    def test_exact_conversions(self) -> None:
        cases = {
            "0": 0,
            "0.000001": 1,
            "1": 1_000_000,
            "1.5": 1_500_000,
            " 2.25 ": 2_250_000,
            "1e2": 100_000_000,
            "0.100000": 100_000,
            7: 7_000_000,
            Decimal("0.123456"): 123_456,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(usd_to_micros(value), expected)

    def test_sums_do_not_drift(self) -> None:
        self.assertEqual(sum(usd_to_micros("0.1") for _ in range(10)), usd_to_micros("1"))

    def test_rejects_invalid_values(self) -> None:
        for bad in (0.1, True, None, [], "", "abc", "NaN", "Infinity", "-0.01", -1, "0.0000001"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                usd_to_micros(bad)

    def test_error_names_field(self) -> None:
        with self.assertRaisesRegex(ValueError, "^task_cap_usd must not be negative"):
            usd_to_micros("-1", "task_cap_usd")
        with self.assertRaisesRegex(ValueError, "more than 6 decimal places"):
            usd_to_micros("1.0000001")

    def test_many_digits_not_rounded(self) -> None:
        self.assertEqual(
            usd_to_micros("12345678901234567890123.456789"),
            12345678901234567890123456789,
        )
        with self.assertRaisesRegex(ValueError, "more than 6 decimal places"):
            usd_to_micros("12345678901234567890123.4567891")


class TestParseSpendRecord(unittest.TestCase):
    def test_normalises_fields(self) -> None:
        self.assertEqual(
            parse_spend_record(rec(" task-a ", " 2026-12-01 ", "3.000001")),
            SpendRecord(task_id="task-a", day="2026-12-01", micros=3_000_001),
        )

    def test_extra_keys_ignored(self) -> None:
        item = {**rec("t", "2026-12-01", "1"), "note": "ignored"}
        self.assertEqual(parse_spend_record(item).micros, 1_000_000)

    def test_missing_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing date, usd"):
            parse_spend_record({"task_id": "t"})

    def test_not_a_mapping(self) -> None:
        for bad in (None, ["t", "2026-12-01", "1"], "t"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "must be a mapping"):
                parse_spend_record(bad)  # type: ignore[arg-type]

    def test_invalid_task_id(self) -> None:
        for bad in ("", "   ", 3, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "task_id"):
                parse_spend_record(rec(bad, "2026-12-01", "1"))

    def test_invalid_date(self) -> None:
        for bad in ("2026-02-30", "yesterday", "", 20261201, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "date"):
                parse_spend_record(rec("t", bad, "1"))

    def test_record_is_frozen(self) -> None:
        record = parse_spend_record(rec("t", "2026-12-01", "1"))
        with self.assertRaises(FrozenInstanceError):
            record.micros = 0  # type: ignore[misc]


class TestBuildBudgetLedger(unittest.TestCase):
    RECORDS = [
        rec("task-b", "2026-12-02", "0.40"),
        rec("task-a", "2026-12-01", "1.25"),
        rec("task-a", "2026-12-02", "0.000001"),
        rec("task-b", "2026-12-01", 2),
    ]

    def test_happy_path_rollups(self) -> None:
        ledger = build_budget_ledger(self.RECORDS)
        self.assertEqual(ledger.total_micros, 3_650_001)
        self.assertEqual(ledger.record_count, 4)
        self.assertEqual(
            ledger.tasks,
            (
                TaskRollup("task-a", 1_250_001, 2, False),
                TaskRollup("task-b", 2_400_000, 2, False),
            ),
        )
        self.assertEqual(
            ledger.days,
            (
                DailyRollup("2026-12-01", 3_250_000, 2, False),
                DailyRollup("2026-12-02", 400_001, 2, False),
            ),
        )
        self.assertIsNone(ledger.task_cap_micros)
        self.assertIsNone(ledger.daily_cap_micros)

    def test_empty_input(self) -> None:
        self.assertEqual(
            build_budget_ledger([], task_cap_usd="1", daily_cap_usd="1"),
            LedgerSummary(
                total_micros=0,
                record_count=0,
                tasks=(),
                days=(),
                task_cap_micros=1_000_000,
                daily_cap_micros=1_000_000,
            ),
        )

    def test_generator_input(self) -> None:
        ledger = build_budget_ledger(r for r in self.RECORDS)
        self.assertEqual(ledger.total_micros, 3_650_001)

    def test_order_independent(self) -> None:
        forward = build_budget_ledger(self.RECORDS, task_cap_usd="2", daily_cap_usd="3")
        backward = build_budget_ledger(self.RECORDS[::-1], task_cap_usd="2", daily_cap_usd="3")
        self.assertEqual(forward, backward)
        self.assertEqual([t.task_id for t in forward.tasks], ["task-a", "task-b"])
        self.assertEqual([d.day for d in forward.days], ["2026-12-01", "2026-12-02"])

    def test_cap_breach_flags(self) -> None:
        ledger = build_budget_ledger(self.RECORDS, task_cap_usd="2", daily_cap_usd="3")
        self.assertEqual(ledger.breached_tasks, ("task-b",))
        self.assertEqual(ledger.breached_days, ("2026-12-01",))
        self.assertEqual(ledger.task_cap_micros, 2_000_000)
        self.assertEqual(ledger.daily_cap_micros, 3_000_000)

    def test_cap_boundary_is_not_a_breach(self) -> None:
        records = [rec("t", "2026-12-01", "0.999999"), rec("t", "2026-12-01", "0.000001")]
        at_cap = build_budget_ledger(records, task_cap_usd="1", daily_cap_usd="1")
        self.assertEqual(at_cap.breached_tasks, ())
        self.assertEqual(at_cap.breached_days, ())
        over_cap = build_budget_ledger(records, task_cap_usd="0.999999", daily_cap_usd="0.999999")
        self.assertEqual(over_cap.breached_tasks, ("t",))
        self.assertEqual(over_cap.breached_days, ("2026-12-01",))

    def test_zero_cap(self) -> None:
        records = [rec("free", "2026-12-01", "0"), rec("paid", "2026-12-01", "0.000001")]
        ledger = build_budget_ledger(records, task_cap_usd=0)
        self.assertEqual(ledger.breached_tasks, ("paid",))
        self.assertEqual(ledger.breached_days, ())

    def test_no_caps_never_breach(self) -> None:
        ledger = build_budget_ledger([rec("t", "2026-12-01", "1000000")])
        self.assertEqual(ledger.breached_tasks, ())
        self.assertEqual(ledger.breached_days, ())

    def test_large_values_exact(self) -> None:
        records = [rec("t", "2026-12-01", "99999999999.999999")] * 3
        ledger = build_budget_ledger(records)
        self.assertEqual(ledger.total_micros, 299_999_999_999_999_997)

    def test_invalid_record_reports_index(self) -> None:
        records = [rec("t", "2026-12-01", "1"), rec("t", "2026-12-01", 0.5)]
        with self.assertRaisesRegex(ValueError, r"^record 1: usd must be a decimal string"):
            build_budget_ledger(records)

    def test_invalid_caps(self) -> None:
        for kwargs in ({"task_cap_usd": "-1"}, {"daily_cap_usd": 1.5}, {"task_cap_usd": "x"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_budget_ledger([], **kwargs)  # type: ignore[arg-type]

    def test_caps_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            build_budget_ledger([], "1")  # type: ignore[misc]

    def test_does_not_mutate_input(self) -> None:
        records = [rec(" t ", "2026-12-01", "1")]
        snapshot = [dict(r) for r in records]
        build_budget_ledger(records)
        self.assertEqual(records, snapshot)


class TestFormatMicros(unittest.TestCase):
    def test_formats(self) -> None:
        self.assertEqual(format_micros(0), "$0.000000")
        self.assertEqual(format_micros(1), "$0.000001")
        self.assertEqual(format_micros(3_650_001), "$3.650001")
        self.assertEqual(format_micros(-1_500_000), "-$1.500000")

    def test_rejects_non_int(self) -> None:
        for bad in (1.0, True, "1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                format_micros(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
