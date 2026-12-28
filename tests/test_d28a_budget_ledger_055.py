import dataclasses
import unittest
from datetime import date
from decimal import Decimal

from repo_ready.d28a_budget_ledger_055 import (
    MICRODOLLARS_PER_USD,
    BudgetLedgerError,
    CapBreach,
    DailyRollup,
    SpendRecord,
    TaskSpend,
    aggregate_by_task,
    check_caps,
    daily_rollups,
    parse_spend_record,
    usd_to_microdollars,
)

D1 = date(2026, 1, 1)
D2 = date(2026, 1, 2)


def rec(task: str, day: date, micro: int) -> SpendRecord:
    return SpendRecord(task_id=task, day=day, microdollars=micro)


class TestUsdConversion(unittest.TestCase):
    def test_exact_conversion(self) -> None:
        self.assertEqual(usd_to_microdollars("1"), 1_000_000)
        self.assertEqual(usd_to_microdollars("1.25"), 1_250_000)
        self.assertEqual(usd_to_microdollars("0.000001"), 1)
        self.assertEqual(usd_to_microdollars("  2.5 "), 2_500_000)
        self.assertEqual(usd_to_microdollars("0"), 0)

    def test_decimal_input(self) -> None:
        self.assertEqual(usd_to_microdollars(Decimal("0.1")), 100_000)
        self.assertEqual(usd_to_microdollars(Decimal("3")), 3_000_000)

    def test_no_float_rounding_drift(self) -> None:
        # 0.1 + 0.2 is inexact in float; microdollar sums must stay exact.
        total = usd_to_microdollars("0.1") + usd_to_microdollars("0.2")
        self.assertEqual(total, 300_000)

    def test_rejects_float(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "string or Decimal"):
            usd_to_microdollars(0.1)  # type: ignore[arg-type]

    def test_rejects_bool(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "not bool"):
            usd_to_microdollars(True)  # type: ignore[arg-type]

    def test_rejects_too_many_decimals(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "at most 6 places"):
            usd_to_microdollars("0.0000001")

    def test_rejects_negative_and_malformed(self) -> None:
        for bad in ["-1", "1e3", "abc", "", "1.", ".5", "1,000", "1.2.3"]:
            with self.subTest(bad=bad):
                with self.assertRaises(BudgetLedgerError):
                    usd_to_microdollars(bad)

    def test_rejects_negative_and_non_finite_decimal(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "non-negative"):
            usd_to_microdollars(Decimal("-0.5"))
        with self.assertRaisesRegex(BudgetLedgerError, "finite"):
            usd_to_microdollars(Decimal("NaN"))


class TestSpendRecordValidation(unittest.TestCase):
    def test_valid_record_is_frozen(self) -> None:
        record = rec("t", D1, 5)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.microdollars = 6  # type: ignore[misc]

    def test_zero_microdollars_allowed(self) -> None:
        self.assertEqual(rec("t", D1, 0).microdollars, 0)

    def test_rejects_empty_or_padded_task_id(self) -> None:
        for bad in ["", " t", "t "]:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(BudgetLedgerError, "task_id"):
                    rec(bad, D1, 1)

    def test_rejects_non_string_task_id(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be a string"):
            rec(7, D1, 1)  # type: ignore[arg-type]

    def test_rejects_non_date_day(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "datetime.date"):
            rec("t", "2026-01-01", 1)  # type: ignore[arg-type]

    def test_rejects_negative_microdollars(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "non-negative"):
            rec("t", D1, -1)

    def test_rejects_float_and_bool_microdollars(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            rec("t", D1, 1.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            rec("t", D1, True)  # type: ignore[arg-type]


class TestParseSpendRecord(unittest.TestCase):
    def test_parses_usd_string_and_iso_day(self) -> None:
        parsed = parse_spend_record({"task_id": "a", "day": "2026-01-01", "usd": "0.5"})
        self.assertEqual(parsed, SpendRecord("a", D1, 500_000))

    def test_parses_microdollars_and_date(self) -> None:
        parsed = parse_spend_record({"task_id": "a", "day": D2, "microdollars": 42})
        self.assertEqual(parsed, SpendRecord("a", D2, 42))

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "mapping"):
            parse_spend_record(["a"])  # type: ignore[arg-type]

    def test_rejects_unknown_keys(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "unknown spend record keys"):
            parse_spend_record({"task_id": "a", "day": D1, "usd": "1", "note": "x"})

    def test_missing_keys(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "missing 'task_id'"):
            parse_spend_record({"day": D1, "usd": "1"})
        with self.assertRaisesRegex(BudgetLedgerError, "missing 'day'"):
            parse_spend_record({"task_id": "a", "usd": "1"})

    def test_requires_exactly_one_amount_field(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "exactly one"):
            parse_spend_record({"task_id": "a", "day": D1})
        with self.assertRaisesRegex(BudgetLedgerError, "exactly one"):
            parse_spend_record({"task_id": "a", "day": D1, "usd": "1", "microdollars": 1})

    def test_rejects_bad_day_strings(self) -> None:
        for bad in ["2026-1-1", "01/01/2026", "2026-02-30", "not-a-day", "2026-01-01T00:00"]:
            with self.subTest(bad=bad):
                with self.assertRaises(BudgetLedgerError):
                    parse_spend_record({"task_id": "a", "day": bad, "usd": "1"})

    def test_rejects_wrong_day_type(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "YYYY-MM-DD"):
            parse_spend_record({"task_id": "a", "day": 20260101, "usd": "1"})

    def test_rejects_bad_amount_types(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            parse_spend_record({"task_id": "a", "day": D1, "microdollars": "5"})
        with self.assertRaisesRegex(BudgetLedgerError, "string or Decimal"):
            parse_spend_record({"task_id": "a", "day": D1, "usd": 1.5})

    def test_rejects_non_string_task_id_in_mapping(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be a string"):
            parse_spend_record({"task_id": None, "day": D1, "usd": "1"})


class TestAggregateByTask(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(aggregate_by_task([]), ())

    def test_sums_and_counts_sorted_by_task(self) -> None:
        result = aggregate_by_task(
            [rec("b", D1, 1), rec("a", D1, 2_000_000), rec("b", D2, 3), rec("a", D2, 0)]
        )
        self.assertEqual(
            result,
            (
                TaskSpend("a", 2_000_000, 2),
                TaskSpend("b", 4, 2),
            ),
        )

    def test_order_independent(self) -> None:
        records = [rec("x", D1, 7), rec("y", D2, 9), rec("x", D2, 11)]
        self.assertEqual(aggregate_by_task(records), aggregate_by_task(list(reversed(records))))

    def test_large_exact_integer_sum(self) -> None:
        big = 10**18
        result = aggregate_by_task([rec("t", D1, big), rec("t", D2, 1)])
        self.assertEqual(result[0].total_microdollars, big + 1)

    def test_rejects_non_record_items(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "expected SpendRecord"):
            aggregate_by_task([{"task_id": "a"}])  # type: ignore[list-item]

    def test_rejects_string_as_records(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "iterable"):
            aggregate_by_task("abc")  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "iterable"):
            aggregate_by_task(5)  # type: ignore[arg-type]


class TestDailyRollups(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(daily_rollups([]), ())

    def test_chronological_rollup(self) -> None:
        result = daily_rollups(
            [rec("a", D2, 5), rec("b", D1, 3), rec("c", D2, 10), rec("a", D1, 0)]
        )
        self.assertEqual(
            result,
            (
                DailyRollup(D1, 3, 2),
                DailyRollup(D2, 15, 2),
            ),
        )

    def test_rejects_invalid_item(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            daily_rollups([None])  # type: ignore[list-item]


class TestCheckCaps(unittest.TestCase):
    def test_no_caps_no_breaches(self) -> None:
        self.assertEqual(check_caps([rec("a", D1, 10)], {}), ())

    def test_no_records_no_breaches(self) -> None:
        self.assertEqual(check_caps([], {"a": 0}), ())

    def test_exactly_at_cap_is_not_breach(self) -> None:
        records = [rec("a", D1, 500), rec("a", D2, 500)]
        self.assertEqual(check_caps(records, {"a": 1000}), ())

    def test_one_microdollar_over_is_breach(self) -> None:
        records = [rec("a", D1, 1001)]
        self.assertEqual(
            check_caps(records, {"a": 1000}),
            (CapBreach("a", 1000, 1001, 1),),
        )

    def test_breaches_sorted_and_uncapped_tasks_ignored(self) -> None:
        records = [
            rec("z", D1, 50),
            rec("m", D1, 30),
            rec("a", D1, 9),
            rec("free", D1, 10**9),
        ]
        breaches = check_caps(records, {"z": 10, "m": 30, "a": 8})
        self.assertEqual(
            breaches,
            (
                CapBreach("a", 8, 9, 1),
                CapBreach("z", 10, 50, 40),
            ),
        )

    def test_zero_cap_with_spend_is_breach(self) -> None:
        self.assertEqual(
            check_caps([rec("a", D1, 1)], {"a": 0}),
            (CapBreach("a", 0, 1, 1),),
        )

    def test_cap_without_spend_is_not_breach(self) -> None:
        self.assertEqual(check_caps([], {"a": 0}), ())

    def test_rejects_negative_cap(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "non-negative"):
            check_caps([], {"a": -1})

    def test_rejects_float_cap(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            check_caps([], {"a": 1.5})  # type: ignore[dict-item]

    def test_rejects_bad_cap_task_id(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "task_id"):
            check_caps([], {"": 1})

    def test_rejects_non_mapping_caps(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "caps must be a mapping"):
            check_caps([], [("a", 1)])  # type: ignore[arg-type]


class TestPublicConstants(unittest.TestCase):
    def test_microdollar_scale(self) -> None:
        self.assertEqual(MICRODOLLARS_PER_USD, 1_000_000)


if __name__ == "__main__":
    unittest.main()
