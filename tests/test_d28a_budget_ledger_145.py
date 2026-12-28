import unittest
from datetime import date, datetime
from decimal import Decimal

from repo_ready.d28a_budget_ledger_145 import (
    MICROS_PER_USD,
    DailyTotal,
    LedgerSummary,
    SpendRecord,
    TaskTotal,
    build_ledger,
    format_micros,
    parse_usd_micros,
)


def rec(task_id: object = "t1", day: object = "2026-01-02", amount_usd: object = "1.00") -> dict:
    return {"task_id": task_id, "day": day, "amount_usd": amount_usd}


class TestParseUsdMicros(unittest.TestCase):
    def test_accepts_supported_types(self) -> None:
        self.assertEqual(parse_usd_micros("1.5"), 1_500_000)
        self.assertEqual(parse_usd_micros(2), 2 * MICROS_PER_USD)
        self.assertEqual(parse_usd_micros(Decimal("0.000001")), 1)
        self.assertEqual(parse_usd_micros("0"), 0)
        self.assertEqual(parse_usd_micros("-0"), 0)

    def test_six_decimal_places_is_the_boundary(self) -> None:
        self.assertEqual(parse_usd_micros("0.123456"), 123_456)
        self.assertEqual(parse_usd_micros("1.2300000"), 1_230_000)
        with self.assertRaisesRegex(ValueError, "more than 6 decimal places"):
            parse_usd_micros("0.0000001")

    def test_large_values_are_exact(self) -> None:
        self.assertEqual(parse_usd_micros("123456789012.345678"), 123_456_789_012_345_678)

    def test_rejects_values_that_cannot_be_converted_exactly(self) -> None:
        for value in ("1234567890123456789012345.123456", "1E+999999"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "too large to convert exactly"):
                    parse_usd_micros(value)

    def test_rejects_wrong_types(self) -> None:
        for value in (1.5, True, None, b"1", [1]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "amount_usd must be a Decimal, int or str"):
                    parse_usd_micros(value)

    def test_rejects_bad_values(self) -> None:
        cases = {
            "abc": "not a valid decimal",
            "": "not a valid decimal",
            "NaN": "must be finite",
            "Infinity": "must be finite",
            "-0.01": "must be non-negative",
        }
        for value, message in cases.items():
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, message):
                    parse_usd_micros(value)

    def test_error_uses_field_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "^task_cap_usd must be non-negative"):
            parse_usd_micros(-1, name="task_cap_usd")


class TestFormatMicros(unittest.TestCase):
    def test_formats(self) -> None:
        self.assertEqual(format_micros(0), "0.000000")
        self.assertEqual(format_micros(1), "0.000001")
        self.assertEqual(format_micros(12_345_678), "12.345678")
        self.assertEqual(format_micros(-1_500_000), "-1.500000")

    def test_rejects_non_int(self) -> None:
        for value in (1.0, True, "1"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_micros(value)  # type: ignore[arg-type]


class TestSpendRecord(unittest.TestCase):
    def test_from_mapping(self) -> None:
        record = SpendRecord.from_mapping(rec(amount_usd="0.25"))
        self.assertEqual(record, SpendRecord("t1", date(2026, 1, 2), 250_000))

    def test_accepts_date_objects(self) -> None:
        record = SpendRecord.from_mapping(rec(day=date(2024, 2, 29)))
        self.assertEqual(record.day, date(2024, 2, 29))

    def test_missing_and_unknown_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing keys: amount_usd, day"):
            SpendRecord.from_mapping({"task_id": "t1"})
        with self.assertRaisesRegex(ValueError, "unknown keys: note"):
            SpendRecord.from_mapping({**rec(), "note": "x"})

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "record must be a mapping"):
            SpendRecord.from_mapping(["t1"])  # type: ignore[arg-type]

    def test_invalid_task_ids(self) -> None:
        with self.assertRaisesRegex(TypeError, "task_id must be a str"):
            SpendRecord.from_mapping(rec(task_id=7))
        for task_id in ("", "   "):
            with self.subTest(task_id=task_id):
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    SpendRecord.from_mapping(rec(task_id=task_id))
        with self.assertRaisesRegex(ValueError, "surrounding whitespace"):
            SpendRecord.from_mapping(rec(task_id=" t1"))

    def test_invalid_days(self) -> None:
        with self.assertRaisesRegex(TypeError, "got datetime"):
            SpendRecord.from_mapping(rec(day=datetime(2026, 1, 2)))
        with self.assertRaisesRegex(TypeError, "got int"):
            SpendRecord.from_mapping(rec(day=20260102))
        for day in ("20260102", "2026-1-2", "2026-01-02T00:00"):
            with self.subTest(day=day):
                with self.assertRaisesRegex(ValueError, "formatted YYYY-MM-DD"):
                    SpendRecord.from_mapping(rec(day=day))
        with self.assertRaisesRegex(ValueError, "not a valid calendar date"):
            SpendRecord.from_mapping(rec(day="2025-02-29"))

    def test_direct_construction_validates(self) -> None:
        with self.assertRaisesRegex(TypeError, "day must be a date"):
            SpendRecord("t1", "2026-01-02", 1)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "amount_micros must be an int"):
            SpendRecord("t1", date(2026, 1, 2), True)
        with self.assertRaisesRegex(ValueError, "amount_micros must be non-negative"):
            SpendRecord("t1", date(2026, 1, 2), -1)


class TestBuildLedger(unittest.TestCase):
    def test_empty_input(self) -> None:
        summary = build_ledger([])
        self.assertEqual(summary, LedgerSummary(0, 0, (), (), None, None))
        self.assertEqual(summary.breached_tasks, ())
        self.assertEqual(summary.breached_days, ())

    def test_exact_sums_and_sorted_output(self) -> None:
        records = [
            rec("beta", "2026-01-03", "0.1"),
            rec("alpha", "2026-01-02", "0.2"),
            rec("beta", "2026-01-02", "0.000001"),
            SpendRecord("alpha", date(2026, 1, 3), 300_000),
        ]
        summary = build_ledger(records)
        self.assertEqual(summary.total_micros, 600_001)
        self.assertEqual(summary.record_count, 4)
        self.assertEqual(
            summary.tasks,
            (TaskTotal("alpha", 500_000, 2, False), TaskTotal("beta", 100_001, 2, False)),
        )
        self.assertEqual(
            summary.days,
            (
                DailyTotal(date(2026, 1, 2), 200_001, 2, False),
                DailyTotal(date(2026, 1, 3), 400_000, 2, False),
            ),
        )

    def test_float_free_sum_is_exact(self) -> None:
        summary = build_ledger([rec(amount_usd="0.1")] * 10)
        self.assertEqual(summary.total_micros, MICROS_PER_USD)

    def test_output_is_independent_of_input_order(self) -> None:
        records = [rec("b", "2026-01-02"), rec("a", "2026-01-01"), rec("c", "2026-01-03")]
        self.assertEqual(build_ledger(records), build_ledger(list(reversed(records))))

    def test_accepts_generators(self) -> None:
        summary = build_ledger(rec(f"t{i}") for i in range(3))
        self.assertEqual([t.task_id for t in summary.tasks], ["t0", "t1", "t2"])

    def test_cap_breach_is_strictly_greater(self) -> None:
        records = [
            rec("at_cap", "2026-01-01", "5"),
            rec("over", "2026-01-02", "5.000001"),
            rec("under", "2026-01-03", "4.999999"),
        ]
        summary = build_ledger(records, task_cap_usd="5", daily_cap_usd=Decimal("5"))
        self.assertEqual(summary.task_cap_micros, 5_000_000)
        self.assertEqual(summary.daily_cap_micros, 5_000_000)
        self.assertEqual(summary.breached_tasks, ("over",))
        self.assertEqual(summary.breached_days, (date(2026, 1, 2),))

    def test_daily_cap_uses_rollup_across_tasks(self) -> None:
        records = [rec("a", amount_usd="3"), rec("b", amount_usd="3")]
        summary = build_ledger(records, task_cap_usd=4, daily_cap_usd=5)
        self.assertEqual(summary.breached_tasks, ())
        self.assertEqual(summary.breached_days, (date(2026, 1, 2),))

    def test_zero_cap(self) -> None:
        records = [rec("free", amount_usd="0"), rec("paid", amount_usd="0.000001")]
        summary = build_ledger(records, task_cap_usd=0)
        self.assertEqual(summary.breached_tasks, ("paid",))

    def test_no_caps_means_no_breaches(self) -> None:
        summary = build_ledger([rec(amount_usd="1000000")])
        self.assertFalse(summary.tasks[0].breached)
        self.assertFalse(summary.days[0].breached)

    def test_invalid_caps(self) -> None:
        with self.assertRaisesRegex(ValueError, "task_cap_usd must be non-negative"):
            build_ledger([], task_cap_usd="-1")
        with self.assertRaisesRegex(TypeError, "daily_cap_usd must be a Decimal, int or str"):
            build_ledger([], daily_cap_usd=1.5)  # type: ignore[arg-type]

    def test_invalid_records_container(self) -> None:
        for value in ("abc", rec(), None, 5):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "records must be an iterable"):
                    build_ledger(value)  # type: ignore[arg-type]

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^record 1: amount_usd must be non-negative"):
            build_ledger([rec(), rec(amount_usd="-1")])
        with self.assertRaisesRegex(TypeError, r"^record 0: record must be a SpendRecord or mapping"):
            build_ledger([("t1", "2026-01-02", "1")])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, r"^record 2: record is missing keys: day"):
            build_ledger([rec(), rec(), {"task_id": "t", "amount_usd": "1"}])

    def test_does_not_mutate_inputs(self) -> None:
        records = [rec("a"), rec("b")]
        snapshot = [dict(r) for r in records]
        build_ledger(records, task_cap_usd="1")
        self.assertEqual(records, snapshot)


if __name__ == "__main__":
    unittest.main()
