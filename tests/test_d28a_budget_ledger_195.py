import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal

from repo_ready.d28a_budget_ledger_195 import (
    BudgetLedger,
    DailyTotal,
    SpendRecord,
    TaskTotal,
    build_budget_ledger,
    format_micros,
    parse_spend_record,
    parse_usd_micros,
)


def record(task_id: object = "t1", day: object = "2026-12-01", usd: object = "1") -> dict:
    return {"task_id": task_id, "day": day, "usd": usd}


class TestParseUsdMicros(unittest.TestCase):
    def test_accepts_exact_amounts(self) -> None:
        self.assertEqual(parse_usd_micros("0"), 0)
        self.assertEqual(parse_usd_micros(3), 3_000_000)
        self.assertEqual(parse_usd_micros("0.000001"), 1)
        self.assertEqual(parse_usd_micros(" 12.5 "), 12_500_000)
        self.assertEqual(parse_usd_micros(Decimal("0.1")), 100_000)
        self.assertEqual(parse_usd_micros("1E+2"), 100_000_000)

    def test_sums_stay_exact_where_floats_drift(self) -> None:
        total = sum(parse_usd_micros("0.1") for _ in range(10))
        self.assertEqual(total, 1_000_000)

    def test_rejects_non_exact_types(self) -> None:
        for value in (0.1, True, None, [1], b"1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must be an int, Decimal or decimal string"):
                    parse_usd_micros(value)

    def test_rejects_malformed_strings(self) -> None:
        for value in ("", "abc", "1,50", "$1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "not a valid decimal amount"):
                    parse_usd_micros(value)

    def test_rejects_non_finite(self) -> None:
        for value in ("NaN", "Infinity", Decimal("-Infinity")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    parse_usd_micros(value)

    def test_rejects_negative(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            parse_usd_micros("-0.000001")

    def test_rejects_sub_microdollar_precision(self) -> None:
        with self.assertRaisesRegex(ValueError, "more than 6 decimal places"):
            parse_usd_micros("0.0000001")

    def test_error_names_field(self) -> None:
        with self.assertRaisesRegex(ValueError, "^cap must not be negative"):
            parse_usd_micros(-1, "cap")


class TestFormatMicros(unittest.TestCase):
    def test_formats_six_decimals(self) -> None:
        self.assertEqual(format_micros(0), "0.000000")
        self.assertEqual(format_micros(1), "0.000001")
        self.assertEqual(format_micros(12_500_000), "12.500000")
        self.assertEqual(format_micros(-1_500_000), "-1.500000")

    def test_round_trips_with_parse(self) -> None:
        for text in ("0.000000", "7.123456", "1000000.000001"):
            with self.subTest(text=text):
                self.assertEqual(format_micros(parse_usd_micros(text)), text)

    def test_rejects_non_int(self) -> None:
        for value in (1.0, "1", False):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "micros must be an int"):
                    format_micros(value)


class TestParseSpendRecord(unittest.TestCase):
    def test_normalizes_fields(self) -> None:
        self.assertEqual(
            parse_spend_record(record(task_id="  build ", usd="2.25")),
            SpendRecord(task_id="build", day="2026-12-01", micros=2_250_000),
        )

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 3 must be a mapping"):
            parse_spend_record(["t1", "2026-12-01", "1"], 3)  # type: ignore[arg-type]

    def test_reports_missing_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 0 is missing day, usd"):
            parse_spend_record({"task_id": "t1"})

    def test_rejects_bad_task_id(self) -> None:
        for task_id in ("", "   ", None, 7):
            with self.subTest(task_id=task_id):
                with self.assertRaisesRegex(ValueError, "task_id must be a non-empty string"):
                    parse_spend_record(record(task_id=task_id))

    def test_rejects_bad_day(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1 day is not a valid ISO date"):
            parse_spend_record(record(day="2026-02-30"), 1)
        for day in ("20261201", "2026-W48-1", " 2026-12-01"):
            with self.subTest(day=day):
                with self.assertRaisesRegex(ValueError, "day is not a valid ISO date"):
                    parse_spend_record(record(day=day))
        with self.assertRaisesRegex(ValueError, "record 1 day must be an ISO date string"):
            parse_spend_record(record(day=20261201), 1)

    def test_rejects_bad_amount_with_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "^record 2 usd must not be negative"):
            parse_spend_record(record(usd="-5"), 2)


class TestBuildBudgetLedger(unittest.TestCase):
    def test_empty_input(self) -> None:
        ledger = build_budget_ledger([], task_cap_usd="1", daily_cap_usd="1")
        self.assertEqual(ledger, BudgetLedger(tasks=(), days=(), total_micros=0, record_count=0))
        self.assertFalse(ledger.breached)

    def test_rolls_up_per_task_and_day(self) -> None:
        ledger = build_budget_ledger(
            [
                record("beta", "2026-12-02", "0.10"),
                record("alpha", "2026-12-01", "1.5"),
                record("beta", "2026-12-01", "0.20"),
                record("alpha", "2026-12-02", 2),
            ]
        )
        self.assertEqual(
            ledger.tasks,
            (
                TaskTotal("alpha", 3_500_000, 2, None, False),
                TaskTotal("beta", 300_000, 2, None, False),
            ),
        )
        self.assertEqual(
            ledger.days,
            (
                DailyTotal("2026-12-01", 1_700_000, 2, None, False),
                DailyTotal("2026-12-02", 2_100_000, 2, None, False),
            ),
        )
        self.assertEqual(ledger.total_micros, 3_800_000)
        self.assertEqual(ledger.record_count, 4)
        self.assertFalse(ledger.breached)

    def test_output_order_is_independent_of_input_order(self) -> None:
        records = [
            record("c", "2026-12-03", "1"),
            record("a", "2026-11-30", "2"),
            record("b", "2026-12-01", "3"),
        ]
        forward = build_budget_ledger(records, task_cap_usd="2")
        backward = build_budget_ledger(list(reversed(records)), task_cap_usd="2")
        self.assertEqual(forward, backward)
        self.assertEqual([t.task_id for t in forward.tasks], ["a", "b", "c"])
        self.assertEqual([d.day for d in forward.days], ["2026-11-30", "2026-12-01", "2026-12-03"])

    def test_cap_boundary_is_inclusive(self) -> None:
        at_cap = build_budget_ledger([record(usd="5")], task_cap_usd="5", daily_cap_usd="5")
        self.assertFalse(at_cap.tasks[0].breached)
        self.assertFalse(at_cap.days[0].breached)
        self.assertFalse(at_cap.breached)

        over = build_budget_ledger([record(usd="5.000001")], task_cap_usd="5", daily_cap_usd="5")
        self.assertTrue(over.tasks[0].breached)
        self.assertTrue(over.days[0].breached)
        self.assertTrue(over.breached)

    def test_task_and_daily_caps_flag_independently(self) -> None:
        ledger = build_budget_ledger(
            [
                record("a", "2026-12-01", "3"),
                record("b", "2026-12-01", "3"),
                record("a", "2026-12-02", "1"),
            ],
            task_cap_usd="3.5",
            daily_cap_usd="5",
        )
        self.assertEqual([(t.task_id, t.breached) for t in ledger.tasks], [("a", True), ("b", False)])
        self.assertEqual(
            [(d.day, d.breached) for d in ledger.days],
            [("2026-12-01", True), ("2026-12-02", False)],
        )
        self.assertEqual(ledger.tasks[0].cap_micros, 3_500_000)
        self.assertEqual(ledger.days[0].cap_micros, 5_000_000)

    def test_zero_cap_breached_by_any_spend(self) -> None:
        ledger = build_budget_ledger(
            [record("free", usd="0"), record("paid", usd="0.000001")], task_cap_usd=0
        )
        self.assertEqual([t.breached for t in ledger.tasks], [False, True])
        self.assertFalse(ledger.days[0].breached)

    def test_normalizes_task_ids_before_grouping(self) -> None:
        ledger = build_budget_ledger([record(" t1 "), record("t1")])
        self.assertEqual(ledger.tasks, (TaskTotal("t1", 2_000_000, 2, None, False),))

    def test_large_totals_stay_exact(self) -> None:
        ledger = build_budget_ledger([record(usd="999999999999.999999")] * 3)
        self.assertEqual(format_micros(ledger.total_micros), "2999999999999.999997")

    def test_accepts_generators(self) -> None:
        ledger = build_budget_ledger(record(usd="1") for _ in range(3))
        self.assertEqual(ledger.record_count, 3)

    def test_does_not_mutate_input(self) -> None:
        records = [record(" t1 ", usd="1.5")]
        build_budget_ledger(records)
        self.assertEqual(records, [record(" t1 ", usd="1.5")])

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "^record 1 usd has more than 6 decimal places"):
            build_budget_ledger([record(), record(usd="0.1234567")])

    def test_rejects_invalid_caps(self) -> None:
        with self.assertRaisesRegex(ValueError, "^task_cap_usd must not be negative"):
            build_budget_ledger([], task_cap_usd="-1")
        with self.assertRaisesRegex(ValueError, "^daily_cap_usd must be an int"):
            build_budget_ledger([], daily_cap_usd=1.5)  # type: ignore[arg-type]

    def test_results_are_frozen(self) -> None:
        ledger = build_budget_ledger([record()])
        with self.assertRaises(FrozenInstanceError):
            ledger.total_micros = 0  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            ledger.tasks[0].breached = True  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
