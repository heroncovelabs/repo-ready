import dataclasses
import unittest
from datetime import date, datetime

from repo_ready.d28a_budget_ledger_105 import (
    MICRODOLLARS_PER_USD,
    BudgetLedgerError,
    CapFlag,
    DailyRollup,
    SpendRecord,
    TaskTotal,
    aggregate_by_task,
    check_daily_caps,
    check_task_caps,
    daily_rollups,
    microdollars_to_usd_string,
    parse_day,
)

D1 = date(2024, 1, 1)
D2 = date(2024, 1, 2)


def rec(task: str = "t1", day: date = D1, amount: int = 1) -> SpendRecord:
    return SpendRecord(task, day, amount)


class TestConstants(unittest.TestCase):
    def test_microdollars_per_usd(self) -> None:
        self.assertEqual(MICRODOLLARS_PER_USD, 1_000_000)


class TestParseDay(unittest.TestCase):
    def test_date_passthrough(self) -> None:
        self.assertEqual(parse_day(D1), D1)

    def test_iso_string(self) -> None:
        self.assertEqual(parse_day("2024-02-29"), date(2024, 2, 29))

    def test_datetime_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            parse_day(datetime(2024, 1, 1, 12, 0))

    def test_bad_iso_string_rejected(self) -> None:
        for bad in ["2024-13-01", "01/02/2024", "", "2024-1-1"]:
            with self.subTest(bad=bad), self.assertRaises(BudgetLedgerError) as cm:
                parse_day(bad)
            self.assertIn("YYYY-MM-DD", str(cm.exception))

    def test_wrong_type_rejected(self) -> None:
        for bad in [None, 20240101, 1.0]:
            with self.subTest(bad=bad), self.assertRaises(BudgetLedgerError):
                parse_day(bad)


class TestMicrodollarsToUsdString(unittest.TestCase):
    def test_formats_exactly(self) -> None:
        self.assertEqual(microdollars_to_usd_string(0), "0.000000")
        self.assertEqual(microdollars_to_usd_string(1), "0.000001")
        self.assertEqual(microdollars_to_usd_string(1_500_000), "1.500000")
        self.assertEqual(microdollars_to_usd_string(12_345_678), "12.345678")

    def test_rejects_negative_and_non_int(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            microdollars_to_usd_string(-1)
        with self.assertRaises(BudgetLedgerError):
            microdollars_to_usd_string(1.5)  # type: ignore[arg-type]


class TestSpendRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = SpendRecord("task-a", D1, 42)
        self.assertEqual((r.task_id, r.day, r.amount_microdollars), ("task-a", D1, 42))

    def test_string_day_is_normalized(self) -> None:
        self.assertEqual(SpendRecord("a", "2024-01-01", 0).day, D1)

    def test_zero_amount_is_boundary_valid(self) -> None:
        self.assertEqual(SpendRecord("a", D1, 0).amount_microdollars, 0)

    def test_frozen(self) -> None:
        r = rec()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.amount_microdollars = 5  # type: ignore[misc]

    def test_empty_task_id_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            SpendRecord("", D1, 1)

    def test_whitespace_task_id_rejected(self) -> None:
        for bad in ["   ", " a", "a "]:
            with self.subTest(bad=bad), self.assertRaises(BudgetLedgerError):
                SpendRecord(bad, D1, 1)

    def test_non_str_task_id_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError) as cm:
            SpendRecord(7, D1, 1)  # type: ignore[arg-type]
        self.assertIn("task_id must be a str", str(cm.exception))

    def test_negative_amount_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, ">= 0"):
            SpendRecord("a", D1, -1)

    def test_float_amount_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            SpendRecord("a", D1, 1.0)  # type: ignore[arg-type]

    def test_bool_amount_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            SpendRecord("a", D1, True)  # type: ignore[arg-type]

    def test_bad_day_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            SpendRecord("a", "not-a-day", 1)


class TestAggregateByTask(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(aggregate_by_task([]), ())

    def test_single_record(self) -> None:
        self.assertEqual(aggregate_by_task([rec("a", amount=5)]), (TaskTotal("a", 5),))

    def test_sums_per_task_across_days(self) -> None:
        out = aggregate_by_task([rec("a", D1, 1), rec("a", D2, 2), rec("b", D1, 10)])
        self.assertEqual(out, (TaskTotal("a", 3), TaskTotal("b", 10)))

    def test_sorted_by_task_id_regardless_of_input_order(self) -> None:
        out = aggregate_by_task([rec("zeta"), rec("alpha"), rec("mid")])
        self.assertEqual([t.task_id for t in out], ["alpha", "mid", "zeta"])

    def test_exact_large_integer_sum(self) -> None:
        big = 10**18
        out = aggregate_by_task([rec("a", amount=big), rec("a", amount=1), rec("a", amount=big)])
        self.assertEqual(out[0].total_microdollars, 2 * big + 1)

    def test_no_float_drift(self) -> None:
        # 0.1 + 0.2 style drift cannot occur with integer microdollars.
        out = aggregate_by_task([rec("a", amount=100_000), rec("a", amount=200_000)])
        self.assertEqual(out[0].total_microdollars, 300_000)

    def test_deterministic_across_calls(self) -> None:
        records = [rec("b", D2, 3), rec("a", D1, 4), rec("b", D1, 5)]
        self.assertEqual(aggregate_by_task(records), aggregate_by_task(list(reversed(records))))

    def test_malformed_item_rejected_with_index(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, r"records\[1\]"):
            aggregate_by_task([rec(), {"task_id": "a"}])  # type: ignore[list-item]

    def test_string_input_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            aggregate_by_task("abc")  # type: ignore[arg-type]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            aggregate_by_task(5)  # type: ignore[arg-type]


class TestDailyRollups(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(daily_rollups([]), ())

    def test_groups_by_task_and_day(self) -> None:
        out = daily_rollups([rec("a", D1, 1), rec("a", D1, 2), rec("a", D2, 4)])
        self.assertEqual(out, (DailyRollup("a", D1, 3), DailyRollup("a", D2, 4)))

    def test_sorted_by_task_then_day(self) -> None:
        out = daily_rollups([rec("b", D1, 1), rec("a", D2, 1), rec("a", D1, 1)])
        self.assertEqual(
            [(r.task_id, r.day) for r in out],
            [("a", D1), ("a", D2), ("b", D1)],
        )

    def test_zero_amount_rollup_kept(self) -> None:
        self.assertEqual(daily_rollups([rec("a", D1, 0)]), (DailyRollup("a", D1, 0),))

    def test_malformed_item_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, r"records\[0\]"):
            daily_rollups([("a", D1, 1)])  # type: ignore[list-item]


class TestCheckTaskCaps(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(check_task_caps([], {}), ())

    def test_breach_when_over_cap(self) -> None:
        out = check_task_caps([TaskTotal("a", 11)], {"a": 10})
        self.assertEqual(out, (CapFlag("a", None, 11, 10, True),))

    def test_exact_cap_is_not_breach(self) -> None:
        out = check_task_caps([TaskTotal("a", 10)], {"a": 10})
        self.assertFalse(out[0].breached)

    def test_one_below_cap_is_not_breach(self) -> None:
        out = check_task_caps([TaskTotal("a", 9)], {"a": 10})
        self.assertFalse(out[0].breached)

    def test_zero_cap_with_zero_spend_is_not_breach(self) -> None:
        out = check_task_caps([TaskTotal("a", 0)], {"a": 0})
        self.assertFalse(out[0].breached)

    def test_zero_cap_with_any_spend_breaches(self) -> None:
        out = check_task_caps([TaskTotal("a", 1)], {"a": 0})
        self.assertTrue(out[0].breached)

    def test_task_without_cap_not_reported(self) -> None:
        out = check_task_caps([TaskTotal("a", 5), TaskTotal("b", 5)], {"a": 10})
        self.assertEqual([f.task_id for f in out], ["a"])

    def test_cap_without_spend_reports_zero_total(self) -> None:
        out = check_task_caps([], {"ghost": 3})
        self.assertEqual(out, (CapFlag("ghost", None, 0, 3, False),))

    def test_output_sorted_by_task_id(self) -> None:
        out = check_task_caps([], {"z": 1, "a": 1, "m": 1})
        self.assertEqual([f.task_id for f in out], ["a", "m", "z"])

    def test_duplicate_total_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "duplicate"):
            check_task_caps([TaskTotal("a", 1), TaskTotal("a", 2)], {"a": 5})

    def test_malformed_total_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, r"totals\[0\]"):
            check_task_caps([("a", 1)], {"a": 5})  # type: ignore[list-item]

    def test_negative_total_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            check_task_caps([TaskTotal("a", -1)], {"a": 5})

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "cap for 'a'"):
            check_task_caps([], {"a": -1})

    def test_bad_cap_key_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            check_task_caps([], {"": 1})

    def test_non_mapping_caps_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            check_task_caps([], [("a", 1)])  # type: ignore[arg-type]

    def test_float_cap_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            check_task_caps([], {"a": 1.5})  # type: ignore[dict-item]


class TestCheckDailyCaps(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(check_daily_caps([], 100), ())

    def test_breach_flag_per_rollup(self) -> None:
        rollups = [DailyRollup("a", D1, 150), DailyRollup("a", D2, 100)]
        out = check_daily_caps(rollups, 100)
        self.assertEqual(
            out,
            (
                CapFlag("a", D1, 150, 100, True),
                CapFlag("a", D2, 100, 100, False),
            ),
        )

    def test_sorted_by_task_then_day(self) -> None:
        rollups = [DailyRollup("b", D1, 1), DailyRollup("a", D2, 1), DailyRollup("a", D1, 1)]
        out = check_daily_caps(rollups, 10)
        self.assertEqual([(f.task_id, f.day) for f in out], [("a", D1), ("a", D2), ("b", D1)])

    def test_zero_cap_boundary(self) -> None:
        out = check_daily_caps([DailyRollup("a", D1, 0), DailyRollup("a", D2, 1)], 0)
        self.assertEqual([f.breached for f in out], [False, True])

    def test_malformed_rollup_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, r"rollups\[0\]"):
            check_daily_caps([TaskTotal("a", 1)], 5)  # type: ignore[list-item]

    def test_negative_daily_cap_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            check_daily_caps([], -1)

    def test_string_rollups_rejected(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            check_daily_caps("abc", 1)  # type: ignore[arg-type]


class TestEndToEnd(unittest.TestCase):
    def test_pipeline(self) -> None:
        records = [
            SpendRecord("build", "2024-01-01", 600_000),
            SpendRecord("build", "2024-01-01", 500_000),
            SpendRecord("build", "2024-01-02", 400_000),
            SpendRecord("lint", "2024-01-01", 50_000),
        ]
        totals = aggregate_by_task(records)
        self.assertEqual(totals, (TaskTotal("build", 1_500_000), TaskTotal("lint", 50_000)))
        self.assertEqual(
            [microdollars_to_usd_string(t.total_microdollars) for t in totals],
            ["1.500000", "0.050000"],
        )
        task_flags = check_task_caps(totals, {"build": 1_000_000, "lint": 50_000})
        self.assertEqual([f.breached for f in task_flags], [True, False])
        day_flags = check_daily_caps(daily_rollups(records), 1_000_000)
        self.assertEqual([f.breached for f in day_flags], [True, False, False])


if __name__ == "__main__":
    unittest.main()
