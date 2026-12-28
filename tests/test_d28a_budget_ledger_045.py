import dataclasses
import datetime as dt
import unittest

from repo_ready.d28a_budget_ledger_045 import (
    MICRODOLLARS_PER_USD,
    BudgetLedgerError,
    CapStatus,
    DailyTotal,
    SpendRecord,
    TaskTotal,
    aggregate_by_task,
    check_caps,
    daily_rollup,
    parse_spend_record,
    usd_to_microdollars,
)

D1 = dt.date(2024, 1, 1)
D2 = dt.date(2024, 1, 2)
D3 = dt.date(2024, 1, 31)


def rec(task: str = "t1", day: dt.date = D1, amount: int = 1) -> SpendRecord:
    return SpendRecord(task_id=task, day=day, amount_microdollars=amount)


class TestSpendRecordValidation(unittest.TestCase):
    def test_valid_record_is_frozen(self) -> None:
        r = rec()
        self.assertEqual(r.task_id, "t1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.amount_microdollars = 5  # type: ignore[misc]

    def test_zero_amount_is_allowed(self) -> None:
        self.assertEqual(rec(amount=0).amount_microdollars, 0)

    def test_rejects_non_str_task_id(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "task_id must be a str"):
            SpendRecord(task_id=7, day=D1, amount_microdollars=1)  # type: ignore[arg-type]

    def test_rejects_bad_task_id_pattern(self) -> None:
        for bad in ("", " t", "-t", "a b", "x" * 129, "t/1"):
            with self.subTest(task_id=bad):
                with self.assertRaisesRegex(BudgetLedgerError, "task_id must be"):
                    rec(task=bad)

    def test_accepts_max_length_task_id(self) -> None:
        self.assertEqual(rec(task="a" * 128).task_id, "a" * 128)

    def test_rejects_non_date_day(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "day must be a datetime.date"):
            SpendRecord(task_id="t1", day="2024-01-01", amount_microdollars=1)  # type: ignore[arg-type]

    def test_rejects_datetime_as_day(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "day must be a datetime.date"):
            SpendRecord(task_id="t1", day=dt.datetime(2024, 1, 1), amount_microdollars=1)  # type: ignore[arg-type]

    def test_rejects_float_amount(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "amount_microdollars must be an int"):
            rec(amount=1.5)  # type: ignore[arg-type]

    def test_rejects_bool_amount(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "amount_microdollars must be an int"):
            rec(amount=True)  # type: ignore[arg-type]

    def test_rejects_negative_amount(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be >= 0, got -1"):
            rec(amount=-1)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            rec(amount=-1)


class TestUsdConversion(unittest.TestCase):
    def test_int_dollars(self) -> None:
        self.assertEqual(usd_to_microdollars(3), 3 * MICRODOLLARS_PER_USD)

    def test_decimal_string_exact(self) -> None:
        self.assertEqual(usd_to_microdollars("12.5"), 12_500_000)
        self.assertEqual(usd_to_microdollars("0.000001"), 1)
        self.assertEqual(usd_to_microdollars("0.1"), 100_000)
        self.assertEqual(usd_to_microdollars("0"), 0)
        self.assertEqual(usd_to_microdollars("7"), 7_000_000)

    def test_rejects_float(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "int or decimal str"):
            usd_to_microdollars(0.1)

    def test_rejects_bool(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must not be a bool"):
            usd_to_microdollars(True)

    def test_rejects_negative_int(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be >= 0"):
            usd_to_microdollars(-1)

    def test_rejects_negative_string(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "non-negative decimal"):
            usd_to_microdollars("-1.0")

    def test_rejects_too_many_fraction_digits(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "at most 6"):
            usd_to_microdollars("0.0000001")

    def test_rejects_malformed_string(self) -> None:
        for bad in ("", "abc", "1e3", " 1", "1,5", "1.", ".5"):
            with self.subTest(value=bad):
                with self.assertRaises(BudgetLedgerError):
                    usd_to_microdollars(bad)


class TestParseSpendRecord(unittest.TestCase):
    def test_parses_mapping_with_iso_day(self) -> None:
        r = parse_spend_record(
            {"task_id": "t1", "day": "2024-01-02", "amount_microdollars": 5}
        )
        self.assertEqual(r, SpendRecord("t1", D2, 5))

    def test_accepts_date_object(self) -> None:
        r = parse_spend_record({"task_id": "t1", "day": D2, "amount_microdollars": 5})
        self.assertEqual(r.day, D2)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be a mapping"):
            parse_spend_record(["t1", "2024-01-01", 1])

    def test_rejects_missing_field(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "missing field"):
            parse_spend_record({"task_id": "t1", "day": "2024-01-01"})

    def test_rejects_unknown_field(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "unknown field"):
            parse_spend_record(
                {"task_id": "t1", "day": "2024-01-01", "amount_microdollars": 1, "x": 1}
            )

    def test_rejects_bad_day_format(self) -> None:
        for bad in ("2024/01/01", "01-01-2024", "2024-1-1", 20240101):
            with self.subTest(day=bad):
                with self.assertRaisesRegex(BudgetLedgerError, "day must be"):
                    parse_spend_record(
                        {"task_id": "t1", "day": bad, "amount_microdollars": 1}
                    )

    def test_rejects_impossible_calendar_day(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "invalid calendar day"):
            parse_spend_record(
                {"task_id": "t1", "day": "2024-02-30", "amount_microdollars": 1}
            )

    def test_rejects_datetime_object(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "not a datetime"):
            parse_spend_record(
                {"task_id": "t1", "day": dt.datetime(2024, 1, 1), "amount_microdollars": 1}
            )

    def test_propagates_amount_error(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "amount_microdollars must be an int"):
            parse_spend_record(
                {"task_id": "t1", "day": "2024-01-01", "amount_microdollars": "5"}
            )


class TestAggregateByTask(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(aggregate_by_task([]), ())

    def test_sums_per_task_sorted(self) -> None:
        out = aggregate_by_task(
            [rec("b", amount=2), rec("a", amount=3), rec("b", D2, amount=5)]
        )
        self.assertEqual(out, (TaskTotal("a", 3), TaskTotal("b", 7)))

    def test_exact_large_integer_sums(self) -> None:
        big = 10**18
        out = aggregate_by_task([rec(amount=big), rec(amount=big), rec(amount=1)])
        self.assertEqual(out[0].total_microdollars, 2 * big + 1)

    def test_accepts_generator(self) -> None:
        out = aggregate_by_task(rec(amount=i) for i in range(4))
        self.assertEqual(out, (TaskTotal("t1", 6),))

    def test_rejects_non_record_item(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, r"records\[1\] must be a SpendRecord"):
            aggregate_by_task([rec(), {"task_id": "t1"}])  # type: ignore[list-item]

    def test_rejects_string_as_records(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "iterable of SpendRecord"):
            aggregate_by_task("abc")  # type: ignore[arg-type]

    def test_rejects_mapping_as_records(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "iterable of SpendRecord"):
            aggregate_by_task({"t1": 1})  # type: ignore[arg-type]

    def test_does_not_mutate_input(self) -> None:
        records = [rec(amount=1), rec(amount=2)]
        snapshot = list(records)
        aggregate_by_task(records)
        self.assertEqual(records, snapshot)


class TestDailyRollup(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(daily_rollup([]), ())

    def test_sums_per_day_sorted_by_date(self) -> None:
        out = daily_rollup(
            [rec(day=D3, amount=1), rec(day=D1, amount=2), rec("t2", D1, amount=4)]
        )
        self.assertEqual(out, (DailyTotal(D1, 6), DailyTotal(D3, 1)))

    def test_zero_amounts_still_produce_day(self) -> None:
        self.assertEqual(daily_rollup([rec(amount=0)]), (DailyTotal(D1, 0),))

    def test_rollup_total_matches_task_total(self) -> None:
        records = [rec("a", D1, 3), rec("b", D2, 4), rec("a", D2, 5)]
        total_by_task = sum(t.total_microdollars for t in aggregate_by_task(records))
        total_by_day = sum(d.total_microdollars for d in daily_rollup(records))
        self.assertEqual(total_by_task, total_by_day)

    def test_rejects_non_record_item(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be a SpendRecord"):
            daily_rollup([None])  # type: ignore[list-item]


class TestCheckCaps(unittest.TestCase):
    def test_empty_records_and_caps(self) -> None:
        self.assertEqual(check_caps([], {}), ())

    def test_no_records_reports_zero_spend(self) -> None:
        out = check_caps([], {"t1": 10})
        self.assertEqual(out, (CapStatus("t1", 0, 10, False),))

    def test_under_equal_and_over_cap(self) -> None:
        records = [rec("under", amount=9), rec("equal", amount=10), rec("over", amount=11)]
        out = check_caps(records, {"under": 10, "equal": 10, "over": 10})
        self.assertEqual(
            out,
            (
                CapStatus("equal", 10, 10, False),
                CapStatus("over", 11, 10, True),
                CapStatus("under", 9, 10, False),
            ),
        )

    def test_zero_cap_with_zero_spend_is_not_breach(self) -> None:
        self.assertEqual(check_caps([rec(amount=0)], {"t1": 0})[0].breached, False)

    def test_zero_cap_with_any_spend_is_breach(self) -> None:
        self.assertEqual(check_caps([rec(amount=1)], {"t1": 0})[0].breached, True)

    def test_uncapped_tasks_are_not_reported(self) -> None:
        out = check_caps([rec("free", amount=100)], {"other": 5})
        self.assertEqual([s.task_id for s in out], ["other"])

    def test_spend_is_summed_across_days(self) -> None:
        out = check_caps([rec(day=D1, amount=6), rec(day=D2, amount=6)], {"t1": 10})
        self.assertEqual(out[0].spent_microdollars, 12)
        self.assertTrue(out[0].breached)

    def test_rejects_non_mapping_caps(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "caps must be a mapping"):
            check_caps([], [("t1", 1)])  # type: ignore[arg-type]

    def test_rejects_bad_cap_task_id(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "task_id must be"):
            check_caps([], {"bad id": 1})

    def test_rejects_negative_cap(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "cap for task 't1' must be >= 0"):
            check_caps([], {"t1": -1})

    def test_rejects_float_cap(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            check_caps([], {"t1": 1.0})  # type: ignore[dict-item]

    def test_rejects_non_record_item(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be a SpendRecord"):
            check_caps(["t1"], {"t1": 1})  # type: ignore[list-item]


class TestDeterminism(unittest.TestCase):
    def test_output_independent_of_input_order(self) -> None:
        records = [rec("b", D2, 3), rec("a", D1, 1), rec("b", D1, 2), rec("c", D3, 7)]
        caps = {"c": 5, "a": 1, "b": 100}
        self.assertEqual(aggregate_by_task(records), aggregate_by_task(reversed(records)))
        self.assertEqual(daily_rollup(records), daily_rollup(reversed(records)))
        self.assertEqual(
            check_caps(records, caps), check_caps(reversed(records), dict(reversed(list(caps.items()))))
        )

    def test_repeated_calls_identical(self) -> None:
        records = [rec("a", D1, 1), rec("b", D2, 2)]
        self.assertEqual(aggregate_by_task(records), aggregate_by_task(records))


if __name__ == "__main__":
    unittest.main()
