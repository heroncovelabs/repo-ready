import dataclasses
import unittest

from repo_ready.d28a_budget_ledger_095 import (
    BudgetLedgerError,
    CapFlag,
    DailyRollup,
    SpendRecord,
    TaskTotal,
    check_daily_cap,
    check_task_caps,
    daily_rollups,
    parse_record,
    parse_records,
    task_totals,
    total_microdollars,
)


def rec(task="t1", day="2026-01-01", amount=1):
    return {"task_id": task, "day": day, "amount_microdollars": amount}


class TestParseRecord(unittest.TestCase):
    def test_valid_mapping(self):
        r = parse_record(rec("a", "2026-02-28", 0))
        self.assertEqual(r, SpendRecord("a", "2026-02-28", 0))

    def test_spend_record_passthrough(self):
        r = SpendRecord("a", "2026-01-01", 5)
        self.assertEqual(parse_record(r), r)

    def test_missing_key(self):
        bad = rec()
        del bad["day"]
        with self.assertRaisesRegex(BudgetLedgerError, "missing keys"):
            parse_record(bad)

    def test_unknown_key(self):
        with self.assertRaisesRegex(BudgetLedgerError, "unknown keys"):
            parse_record({**rec(), "currency": "USD"})

    def test_non_mapping(self):
        with self.assertRaisesRegex(BudgetLedgerError, "mapping or SpendRecord"):
            parse_record(["t1", "2026-01-01", 1])

    def test_task_id_not_str(self):
        with self.assertRaisesRegex(BudgetLedgerError, "task_id must be a str"):
            parse_record(rec(task=7))

    def test_task_id_empty(self):
        with self.assertRaisesRegex(BudgetLedgerError, "non-empty"):
            parse_record(rec(task=""))

    def test_task_id_whitespace_padded(self):
        with self.assertRaisesRegex(BudgetLedgerError, "whitespace"):
            parse_record(rec(task=" t1"))

    def test_day_wrong_format(self):
        for bad in ["2026/01/01", "26-01-01", "2026-1-01", "20260101", " 2026-01-01"]:
            with self.subTest(day=bad):
                with self.assertRaisesRegex(BudgetLedgerError, "YYYY-MM-DD"):
                    parse_record(rec(day=bad))

    def test_day_not_calendar_date(self):
        with self.assertRaisesRegex(BudgetLedgerError, "valid calendar date"):
            parse_record(rec(day="2026-02-30"))

    def test_day_not_str(self):
        with self.assertRaisesRegex(BudgetLedgerError, "day must be a str"):
            parse_record(rec(day=20260101))

    def test_amount_float_rejected(self):
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int, got float"):
            parse_record(rec(amount=1.0))

    def test_amount_bool_rejected(self):
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int, got bool"):
            parse_record(rec(amount=True))

    def test_amount_string_rejected(self):
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int, got str"):
            parse_record(rec(amount="5"))

    def test_amount_negative_rejected(self):
        with self.assertRaisesRegex(BudgetLedgerError, "non-negative"):
            parse_record(rec(amount=-1))

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(BudgetLedgerError, ValueError))


class TestParseRecords(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(parse_records([]), ())

    def test_error_reports_index(self):
        with self.assertRaisesRegex(BudgetLedgerError, "^record 2: "):
            parse_records([rec(), rec(), rec(amount=-3)])

    def test_string_rejected_as_collection(self):
        with self.assertRaisesRegex(BudgetLedgerError, "iterable of records"):
            parse_records("abc")

    def test_mapping_rejected_as_collection(self):
        with self.assertRaisesRegex(BudgetLedgerError, "iterable of records"):
            parse_records(rec())

    def test_non_iterable_rejected(self):
        with self.assertRaisesRegex(BudgetLedgerError, "iterable of records"):
            parse_records(42)


class TestTotals(unittest.TestCase):
    def test_empty_total_is_zero(self):
        self.assertEqual(total_microdollars([]), 0)

    def test_exact_integer_sum_beyond_float_precision(self):
        big = 2**53 + 1
        recs = parse_records([rec(amount=big), rec(amount=1)])
        self.assertEqual(total_microdollars(recs), 2**53 + 2)

    def test_total_validates_inputs(self):
        with self.assertRaises(BudgetLedgerError):
            total_microdollars([rec(amount=0.5)])

    def test_task_totals_sorted_and_counted(self):
        recs = parse_records(
            [
                rec("b", amount=5),
                rec("a", amount=2),
                rec("b", amount=7),
                rec("a", amount=0),
            ]
        )
        self.assertEqual(
            task_totals(recs),
            (TaskTotal("a", 2, 2), TaskTotal("b", 12, 2)),
        )

    def test_task_totals_empty(self):
        self.assertEqual(task_totals([]), ())

    def test_task_totals_is_case_sensitive_and_exact(self):
        recs = parse_records([rec("A", amount=1), rec("a", amount=1)])
        self.assertEqual(
            [t.task_id for t in task_totals(recs)], ["A", "a"]
        )

    def test_daily_rollups_sorted_by_day(self):
        recs = parse_records(
            [
                rec(day="2026-03-01", amount=4),
                rec(day="2026-01-31", amount=1),
                rec(day="2026-03-01", amount=6),
                rec(day="2026-02-28", amount=0),
            ]
        )
        self.assertEqual(
            daily_rollups(recs),
            (
                DailyRollup("2026-01-31", 1, 1),
                DailyRollup("2026-02-28", 0, 1),
                DailyRollup("2026-03-01", 10, 2),
            ),
        )

    def test_daily_rollups_empty(self):
        self.assertEqual(daily_rollups([]), ())

    def test_rollup_totals_match_grand_total(self):
        recs = parse_records(
            [rec("x", "2026-01-02", 3), rec("y", "2026-01-03", 9), rec("x", "2026-01-02", 1)]
        )
        self.assertEqual(
            sum(d.total_microdollars for d in daily_rollups(recs)),
            total_microdollars(recs),
        )


class TestCapFlags(unittest.TestCase):
    def test_task_cap_breach_and_boundary(self):
        recs = parse_records(
            [rec("over", amount=11), rec("exact", amount=10), rec("under", amount=9)]
        )
        flags = check_task_caps(recs, {"over": 10, "exact": 10, "under": 10})
        self.assertEqual(
            flags,
            (
                CapFlag("exact", 10, 10, False),
                CapFlag("over", 11, 10, True),
                CapFlag("under", 9, 10, False),
            ),
        )

    def test_capped_task_without_spend_is_listed_as_zero(self):
        flags = check_task_caps([], {"idle": 0})
        self.assertEqual(flags, (CapFlag("idle", 0, 0, False),))

    def test_uncapped_spend_is_ignored(self):
        recs = parse_records([rec("free", amount=10**9)])
        self.assertEqual(check_task_caps(recs, {}), ())

    def test_task_cap_flags_sorted(self):
        flags = check_task_caps([], {"z": 1, "a": 1, "m": 1})
        self.assertEqual([f.key for f in flags], ["a", "m", "z"])

    def test_task_cap_rejects_non_mapping(self):
        with self.assertRaisesRegex(BudgetLedgerError, "caps must be a mapping"):
            check_task_caps([], [("a", 1)])

    def test_task_cap_rejects_bad_task_id(self):
        with self.assertRaisesRegex(BudgetLedgerError, "task_id"):
            check_task_caps([], {"": 1})

    def test_task_cap_rejects_float_cap(self):
        with self.assertRaisesRegex(BudgetLedgerError, "cap must be an int, got float"):
            check_task_caps([], {"a": 1.5})

    def test_task_cap_rejects_negative_cap(self):
        with self.assertRaisesRegex(BudgetLedgerError, "cap must be non-negative"):
            check_task_caps([], {"a": -1})

    def test_task_cap_rejects_bool_cap(self):
        with self.assertRaisesRegex(BudgetLedgerError, "cap must be an int, got bool"):
            check_task_caps([], {"a": True})

    def test_daily_cap_breach_and_boundary(self):
        recs = parse_records(
            [
                rec(day="2026-01-01", amount=5),
                rec(day="2026-01-01", amount=5),
                rec(day="2026-01-02", amount=11),
                rec(day="2026-01-03", amount=3),
            ]
        )
        self.assertEqual(
            check_daily_cap(recs, 10),
            (
                CapFlag("2026-01-01", 10, 10, False),
                CapFlag("2026-01-02", 11, 10, True),
                CapFlag("2026-01-03", 3, 10, False),
            ),
        )

    def test_daily_cap_empty_and_zero_cap(self):
        self.assertEqual(check_daily_cap([], 5), ())
        recs = parse_records([rec(amount=0), rec(day="2026-01-02", amount=1)])
        self.assertEqual(
            check_daily_cap(recs, 0),
            (
                CapFlag("2026-01-01", 0, 0, False),
                CapFlag("2026-01-02", 1, 0, True),
            ),
        )

    def test_daily_cap_rejects_invalid_cap(self):
        with self.assertRaisesRegex(BudgetLedgerError, "daily cap must be an int"):
            check_daily_cap([], "10")
        with self.assertRaisesRegex(BudgetLedgerError, "daily cap must be non-negative"):
            check_daily_cap([], -10)

    def test_daily_cap_validates_records(self):
        with self.assertRaisesRegex(BudgetLedgerError, "record 0"):
            check_daily_cap([{"task_id": "t", "day": "bad", "amount_microdollars": 1}], 1)


class TestImmutabilityAndDeterminism(unittest.TestCase):
    def test_records_are_frozen(self):
        r = SpendRecord("a", "2026-01-01", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.amount_microdollars = 2  # type: ignore[misc]

    def test_repeated_calls_are_identical(self):
        raws = [rec("b", "2026-01-02", 4), rec("a", "2026-01-01", 2)]
        first = (task_totals(parse_records(raws)), daily_rollups(parse_records(raws)))
        second = (task_totals(parse_records(raws)), daily_rollups(parse_records(raws)))
        self.assertEqual(first, second)

    def test_input_order_does_not_change_output(self):
        raws = [rec("b", "2026-01-02", 4), rec("a", "2026-01-01", 2), rec("a", "2026-01-02", 1)]
        self.assertEqual(
            task_totals(parse_records(raws)),
            task_totals(parse_records(list(reversed(raws)))),
        )
        self.assertEqual(
            check_task_caps(parse_records(raws), {"a": 2, "b": 3}),
            check_task_caps(parse_records(list(reversed(raws))), {"a": 2, "b": 3}),
        )

    def test_inputs_not_mutated(self):
        raw = rec("a", amount=3)
        snapshot = dict(raw)
        parse_records([raw])
        self.assertEqual(raw, snapshot)


if __name__ == "__main__":
    unittest.main()
