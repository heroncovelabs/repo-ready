import datetime as dt
import unittest

from repo_ready.d28a_budget_ledger_005 import (
    MAX_AMOUNT_MICRODOLLARS,
    BudgetLedgerError,
    CapStatus,
    DailyRollup,
    SpendRecord,
    cap_statuses,
    daily_rollup,
    parse_record,
    total_by_task,
)

D1 = dt.date(2024, 1, 1)
D2 = dt.date(2024, 1, 2)


def rec(task: str, day: dt.date, amount: int) -> SpendRecord:
    return SpendRecord(task_id=task, day=day, amount_microdollars=amount)


class TestTotalByTask(unittest.TestCase):
    def test_happy_path_sums_exactly(self) -> None:
        records = [rec("a", D1, 1), rec("b", D1, 2), rec("a", D2, 3)]
        self.assertEqual(total_by_task(records), {"a": 4, "b": 2})

    def test_exact_integer_sum_no_float_drift(self) -> None:
        records = [rec("a", D1, 100_000_001), rec("a", D2, 100_000_002)]
        total = total_by_task(records)["a"]
        self.assertIsInstance(total, int)
        self.assertEqual(total, 200_000_003)

    def test_keys_sorted_regardless_of_input_order(self) -> None:
        records = [rec("zeta", D1, 1), rec("alpha", D1, 1), rec("mid", D1, 1)]
        self.assertEqual(list(total_by_task(records)), ["alpha", "mid", "zeta"])

    def test_empty_input_yields_empty_dict(self) -> None:
        self.assertEqual(total_by_task([]), {})

    def test_zero_amounts_are_counted_as_zero(self) -> None:
        self.assertEqual(total_by_task([rec("a", D1, 0)]), {"a": 0})

    def test_boundary_max_amount_accepted(self) -> None:
        self.assertEqual(
            total_by_task([rec("a", D1, MAX_AMOUNT_MICRODOLLARS)])["a"],
            MAX_AMOUNT_MICRODOLLARS,
        )

    def test_overflowing_total_rejected(self) -> None:
        records = [rec("a", D1, MAX_AMOUNT_MICRODOLLARS), rec("a", D2, 1)]
        with self.assertRaisesRegex(BudgetLedgerError, "overflows"):
            total_by_task(records)

    def test_non_record_item_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, r"records\[1\] must be a SpendRecord"):
            total_by_task([rec("a", D1, 1), {"task_id": "a"}])  # type: ignore[list-item]


class TestDailyRollup(unittest.TestCase):
    def test_happy_path_groups_by_day_and_task(self) -> None:
        records = [rec("b", D1, 5), rec("a", D1, 2), rec("a", D1, 3), rec("a", D2, 7)]
        rollups = daily_rollup(records)
        self.assertEqual(
            rollups,
            (
                DailyRollup(day=D1, total_microdollars=10, by_task=(("a", 5), ("b", 5))),
                DailyRollup(day=D2, total_microdollars=7, by_task=(("a", 7),)),
            ),
        )

    def test_days_sorted_regardless_of_input_order(self) -> None:
        rollups = daily_rollup([rec("a", D2, 1), rec("a", D1, 1)])
        self.assertEqual([r.day for r in rollups], [D1, D2])

    def test_empty_input_yields_empty_tuple(self) -> None:
        self.assertEqual(daily_rollup([]), ())

    def test_zero_spend_day_is_reported(self) -> None:
        rollups = daily_rollup([rec("a", D1, 0)])
        self.assertEqual(rollups[0].total_microdollars, 0)
        self.assertEqual(rollups[0].by_task, (("a", 0),))

    def test_daily_overflow_rejected(self) -> None:
        records = [rec("a", D1, MAX_AMOUNT_MICRODOLLARS), rec("b", D1, 1)]
        with self.assertRaisesRegex(BudgetLedgerError, "overflows"):
            daily_rollup(records)

    def test_non_record_item_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be a SpendRecord"):
            daily_rollup(["not a record"])  # type: ignore[list-item]


class TestCapStatuses(unittest.TestCase):
    def test_total_happy_path_flags_breach(self) -> None:
        records = [rec("a", D1, 60), rec("a", D2, 60), rec("b", D1, 10)]
        statuses = cap_statuses(records, {"a": 100, "b": 10})
        self.assertEqual(
            statuses,
            (
                CapStatus("a", None, 120, 100, True, 20),
                CapStatus("b", None, 10, 10, False, 0),
            ),
        )

    def test_total_uncapped_tasks_ignored(self) -> None:
        statuses = cap_statuses([rec("free", D1, 999)], {"a": 1})
        self.assertEqual([s.task_id for s in statuses], ["a"])
        self.assertEqual(statuses[0].spent_microdollars, 0)
        self.assertFalse(statuses[0].breached)

    def test_total_boundary_equal_to_cap_is_not_breach(self) -> None:
        statuses = cap_statuses([rec("a", D1, 100)], {"a": 100})
        self.assertFalse(statuses[0].breached)
        self.assertEqual(statuses[0].excess_microdollars, 0)

    def test_total_boundary_one_over_cap_is_breach(self) -> None:
        statuses = cap_statuses([rec("a", D1, 101)], {"a": 100})
        self.assertTrue(statuses[0].breached)
        self.assertEqual(statuses[0].excess_microdollars, 1)

    def test_zero_cap_with_zero_spend_is_not_breach(self) -> None:
        statuses = cap_statuses([rec("a", D1, 0)], {"a": 0})
        self.assertFalse(statuses[0].breached)

    def test_empty_records_and_caps(self) -> None:
        self.assertEqual(cap_statuses([], {}), ())
        self.assertEqual(
            cap_statuses([], {"a": 5}),
            (CapStatus("a", None, 0, 5, False, 0),),
        )

    def test_daily_happy_path_per_day_breach(self) -> None:
        records = [rec("a", D1, 50), rec("a", D1, 60), rec("a", D2, 100), rec("b", D1, 999)]
        statuses = cap_statuses(records, {"a": 100}, period="daily")
        self.assertEqual(
            statuses,
            (
                CapStatus("a", D1, 110, 100, True, 10),
                CapStatus("a", D2, 100, 100, False, 0),
            ),
        )

    def test_daily_ordering_is_by_day_then_task(self) -> None:
        records = [rec("b", D1, 1), rec("a", D2, 1), rec("a", D1, 1)]
        statuses = cap_statuses(records, {"a": 5, "b": 5}, period="daily")
        self.assertEqual([(s.day, s.task_id) for s in statuses], [(D1, "a"), (D1, "b"), (D2, "a")])

    def test_daily_without_records_yields_nothing(self) -> None:
        self.assertEqual(cap_statuses([], {"a": 1}, period="daily"), ())

    def test_invalid_period_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "period must be"):
            cap_statuses([], {}, period="weekly")  # type: ignore[arg-type]

    def test_caps_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "caps must be a mapping"):
            cap_statuses([], [("a", 1)])  # type: ignore[arg-type]

    def test_negative_cap_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be >= 0"):
            cap_statuses([], {"a": -1})

    def test_float_cap_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            cap_statuses([], {"a": 1.5})  # type: ignore[dict-item]

    def test_bool_cap_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            cap_statuses([], {"a": True})  # type: ignore[dict-item]

    def test_blank_cap_task_id_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "task_id must be non-empty"):
            cap_statuses([], {"": 1})

    def test_non_record_item_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be a SpendRecord"):
            cap_statuses([{"task_id": "a"}], {"a": 1})  # type: ignore[list-item]


class TestSpendRecordValidation(unittest.TestCase):
    def test_happy_path_construction(self) -> None:
        r = SpendRecord("a", D1, 0)
        self.assertEqual((r.task_id, r.day, r.amount_microdollars), ("a", D1, 0))

    def test_frozen(self) -> None:
        r = SpendRecord("a", D1, 1)
        with self.assertRaises(Exception):
            r.amount_microdollars = 2  # type: ignore[misc]

    def test_non_str_task_id_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "task_id must be a str"):
            SpendRecord(7, D1, 1)  # type: ignore[arg-type]

    def test_empty_task_id_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "task_id must be non-empty"):
            SpendRecord("", D1, 1)

    def test_whitespace_padded_task_id_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "no leading or trailing whitespace"):
            SpendRecord(" a", D1, 1)

    def test_datetime_day_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "not a datetime"):
            SpendRecord("a", dt.datetime(2024, 1, 1), 1)  # type: ignore[arg-type]

    def test_string_day_in_record_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "day must be a datetime.date"):
            SpendRecord("a", "2024-01-01", 1)  # type: ignore[arg-type]

    def test_negative_amount_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be >= 0"):
            SpendRecord("a", D1, -1)

    def test_float_amount_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            SpendRecord("a", D1, 1.0)  # type: ignore[arg-type]

    def test_bool_amount_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            SpendRecord("a", D1, True)  # type: ignore[arg-type]

    def test_amount_above_max_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be <="):
            SpendRecord("a", D1, MAX_AMOUNT_MICRODOLLARS + 1)


class TestParseRecord(unittest.TestCase):
    def test_happy_path_with_date(self) -> None:
        r = parse_record({"task_id": "a", "day": D1, "amount_microdollars": 5})
        self.assertEqual(r, SpendRecord("a", D1, 5))

    def test_happy_path_with_iso_string_day(self) -> None:
        r = parse_record({"task_id": "a", "day": "2024-01-01", "amount_microdollars": 5})
        self.assertEqual(r.day, D1)

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "record must be a mapping"):
            parse_record(["a", D1, 1])

    def test_missing_key_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "missing keys"):
            parse_record({"task_id": "a", "day": D1})

    def test_unknown_key_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "unknown keys"):
            parse_record({"task_id": "a", "day": D1, "amount_microdollars": 1, "usd": 1})

    def test_malformed_iso_string_rejected(self) -> None:
        for bad in ("2024-13-01", "01/01/2024", "2024-1-1", ""):
            with self.subTest(day=bad):
                with self.assertRaisesRegex(BudgetLedgerError, "ISO date"):
                    parse_record({"task_id": "a", "day": bad, "amount_microdollars": 1})

    def test_datetime_in_mapping_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "not a datetime"):
            parse_record(
                {"task_id": "a", "day": dt.datetime(2024, 1, 1), "amount_microdollars": 1}
            )

    def test_wrong_day_type_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "day must be a date or ISO string"):
            parse_record({"task_id": "a", "day": 20240101, "amount_microdollars": 1})

    def test_invalid_amount_in_mapping_rejected(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            parse_record({"task_id": "a", "day": D1, "amount_microdollars": "5"})


if __name__ == "__main__":
    unittest.main()
