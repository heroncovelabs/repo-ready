import dataclasses
import unittest

from repo_ready.d28a_budget_ledger_155 import (
    DayTotal,
    Ledger,
    LedgerError,
    SpendRecord,
    TaskTotal,
    build_ledger,
    parse_record,
)


def rec(task: str = "t1", day: str = "2026-01-01", micro: int = 1) -> dict:
    return {"task_id": task, "day": day, "microdollars": micro}


class TestParseRecord(unittest.TestCase):
    def test_happy_path_returns_spend_record(self) -> None:
        r = parse_record(rec("job-a", "2026-02-28", 42))
        self.assertEqual(r, SpendRecord("job-a", "2026-02-28", 42))

    def test_zero_amount_is_allowed(self) -> None:
        self.assertEqual(parse_record(rec(micro=0)).microdollars, 0)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be a mapping"):
            parse_record(["t1", "2026-01-01", 1])

    def test_rejects_missing_key(self) -> None:
        bad = rec()
        del bad["day"]
        with self.assertRaisesRegex(LedgerError, "missing keys"):
            parse_record(bad)

    def test_rejects_unexpected_key(self) -> None:
        with self.assertRaisesRegex(LedgerError, "unexpected keys"):
            parse_record({**rec(), "usd": 1.0})

    def test_rejects_empty_task_id(self) -> None:
        with self.assertRaisesRegex(LedgerError, "task_id must be non-empty"):
            parse_record(rec(task=""))

    def test_rejects_padded_task_id(self) -> None:
        with self.assertRaisesRegex(LedgerError, "surrounding whitespace"):
            parse_record(rec(task=" t1"))

    def test_rejects_non_string_task_id(self) -> None:
        with self.assertRaisesRegex(LedgerError, "task_id must be a string"):
            parse_record(rec(task=7))

    def test_rejects_non_iso_day(self) -> None:
        for bad in ["2026/01/01", "01-01-2026", "2026-1-1", "20260101", ""]:
            with self.subTest(day=bad), self.assertRaisesRegex(LedgerError, "YYYY-MM-DD"):
                parse_record(rec(day=bad))

    def test_rejects_impossible_calendar_day(self) -> None:
        with self.assertRaisesRegex(LedgerError, "not a valid calendar date"):
            parse_record(rec(day="2026-02-30"))

    def test_rejects_non_string_day(self) -> None:
        with self.assertRaisesRegex(LedgerError, "day must be a string"):
            parse_record(rec(day=20260101))

    def test_rejects_negative_microdollars(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be >= 0"):
            parse_record(rec(micro=-1))

    def test_rejects_float_microdollars(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be an int"):
            parse_record(rec(micro=1.5))

    def test_rejects_bool_microdollars(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be an int"):
            parse_record(rec(micro=True))

    def test_spend_record_is_frozen(self) -> None:
        r = SpendRecord("t1", "2026-01-01", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.microdollars = 2  # type: ignore[misc]

    def test_spend_record_constructor_validates(self) -> None:
        with self.assertRaises(LedgerError):
            SpendRecord("t1", "2026-01-01", -5)


class TestBuildLedgerHappyPath(unittest.TestCase):
    def test_exact_integer_sums_per_task(self) -> None:
        records = [
            rec("b", "2026-01-01", 1_000_001),
            rec("a", "2026-01-01", 2),
            rec("a", "2026-01-02", 999_999_999_999_999_999),
        ]
        ledger = build_ledger(records)
        self.assertEqual(
            ledger.tasks,
            (
                TaskTotal("a", 999_999_999_999_999_999 + 2, 2),
                TaskTotal("b", 1_000_001, 1),
            ),
        )
        self.assertIsInstance(ledger.tasks[0].total_microdollars, int)

    def test_daily_rollups_sum_across_tasks(self) -> None:
        records = [
            rec("a", "2026-03-02", 5),
            rec("b", "2026-03-01", 7),
            rec("a", "2026-03-01", 11),
        ]
        ledger = build_ledger(records)
        self.assertEqual(
            ledger.days,
            (
                DayTotal("2026-03-01", 18, 2),
                DayTotal("2026-03-02", 5, 1),
            ),
        )

    def test_total_microdollars_property(self) -> None:
        ledger = build_ledger([rec("a", micro=3), rec("b", micro=4)])
        self.assertEqual(ledger.total_microdollars, 7)

    def test_accepts_spend_record_instances(self) -> None:
        ledger = build_ledger([SpendRecord("a", "2026-01-01", 9)])
        self.assertEqual(ledger.tasks, (TaskTotal("a", 9, 1),))

    def test_accepts_generic_iterable(self) -> None:
        ledger = build_ledger(iter([rec("a", micro=2)]))
        self.assertEqual(ledger.total_microdollars, 2)

    def test_no_caps_means_no_flags(self) -> None:
        ledger = build_ledger([rec("a", micro=10)])
        self.assertEqual(ledger.breaches, ())
        self.assertIsNone(ledger.tasks[0].cap_microdollars)
        self.assertFalse(ledger.tasks[0].over_cap)
        self.assertIsNone(ledger.days[0].cap_microdollars)
        self.assertFalse(ledger.days[0].over_cap)

    def test_result_is_ledger_instance(self) -> None:
        self.assertIsInstance(build_ledger([]), Ledger)


class TestDeterministicOrdering(unittest.TestCase):
    def test_tasks_sorted_by_id_regardless_of_input_order(self) -> None:
        records = [rec("zeta"), rec("alpha"), rec("Mid"), rec("alpha", "2026-01-02")]
        ids = [t.task_id for t in build_ledger(records).tasks]
        self.assertEqual(ids, ["Mid", "alpha", "zeta"])

    def test_days_sorted_chronologically(self) -> None:
        records = [rec(day="2026-12-31"), rec(day="2026-01-01"), rec(day="2026-02-01")]
        days = [d.day for d in build_ledger(records).days]
        self.assertEqual(days, ["2026-01-01", "2026-02-01", "2026-12-31"])

    def test_same_input_reversed_gives_equal_ledger(self) -> None:
        records = [rec("a", "2026-01-01", 3), rec("b", "2026-01-02", 4), rec("a", "2026-01-02", 5)]
        self.assertEqual(build_ledger(records), build_ledger(list(reversed(records))))

    def test_repeated_calls_are_deterministic(self) -> None:
        records = [rec("a", micro=1), rec("b", micro=2)]
        self.assertEqual(build_ledger(records), build_ledger(records))


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_records_gives_empty_ledger(self) -> None:
        ledger = build_ledger([])
        self.assertEqual(ledger, Ledger())
        self.assertEqual(ledger.tasks, ())
        self.assertEqual(ledger.days, ())
        self.assertEqual(ledger.total_microdollars, 0)
        self.assertEqual(ledger.breaches, ())

    def test_empty_records_with_caps_still_empty(self) -> None:
        ledger = build_ledger([], task_caps={"a": 0}, daily_cap=0)
        self.assertEqual(ledger, Ledger())

    def test_zero_spend_total_is_zero_not_breach_at_zero_cap(self) -> None:
        ledger = build_ledger([rec("a", micro=0)], task_caps={"a": 0}, daily_cap=0)
        self.assertEqual(ledger.tasks[0].total_microdollars, 0)
        self.assertFalse(ledger.tasks[0].over_cap)
        self.assertFalse(ledger.days[0].over_cap)

    def test_cap_equal_to_total_is_not_breach(self) -> None:
        ledger = build_ledger([rec("a", micro=100)], task_caps={"a": 100}, daily_cap=100)
        self.assertFalse(ledger.tasks[0].over_cap)
        self.assertFalse(ledger.days[0].over_cap)
        self.assertEqual(ledger.breaches, ())

    def test_cap_one_below_total_is_breach(self) -> None:
        ledger = build_ledger([rec("a", micro=100)], task_caps={"a": 99}, daily_cap=99)
        self.assertTrue(ledger.tasks[0].over_cap)
        self.assertTrue(ledger.days[0].over_cap)

    def test_large_integer_boundary(self) -> None:
        big = 10**30
        ledger = build_ledger([rec("a", micro=big), rec("a", micro=1)], task_caps={"a": big})
        self.assertEqual(ledger.tasks[0].total_microdollars, big + 1)
        self.assertTrue(ledger.tasks[0].over_cap)


class TestCapBreaches(unittest.TestCase):
    def test_task_breach_flagged_only_for_capped_task(self) -> None:
        records = [rec("a", micro=50), rec("a", "2026-01-02", 60), rec("b", micro=500)]
        ledger = build_ledger(records, task_caps={"a": 100})
        by_id = {t.task_id: t for t in ledger.tasks}
        self.assertEqual(by_id["a"].total_microdollars, 110)
        self.assertEqual(by_id["a"].cap_microdollars, 100)
        self.assertTrue(by_id["a"].over_cap)
        self.assertIsNone(by_id["b"].cap_microdollars)
        self.assertFalse(by_id["b"].over_cap)

    def test_daily_breach_flagged_per_day(self) -> None:
        records = [
            rec("a", "2026-01-01", 40),
            rec("b", "2026-01-01", 40),
            rec("a", "2026-01-02", 10),
        ]
        ledger = build_ledger(records, daily_cap=50)
        self.assertEqual([d.day for d in ledger.days], ["2026-01-01", "2026-01-02"])
        self.assertTrue(ledger.days[0].over_cap)
        self.assertFalse(ledger.days[1].over_cap)
        self.assertEqual(ledger.days[0].cap_microdollars, 50)

    def test_breaches_property_lists_tasks_then_days(self) -> None:
        records = [rec("a", "2026-01-01", 10), rec("b", "2026-01-01", 10)]
        ledger = build_ledger(records, task_caps={"a": 5, "b": 100}, daily_cap=15)
        self.assertEqual(
            ledger.breaches,
            (ledger.tasks[0], ledger.days[0]),
        )
        self.assertTrue(ledger.breaches[0].over_cap)

    def test_cap_for_unspent_task_is_ignored(self) -> None:
        ledger = build_ledger([rec("a", micro=1)], task_caps={"ghost": 0})
        self.assertEqual([t.task_id for t in ledger.tasks], ["a"])
        self.assertEqual(ledger.breaches, ())

    def test_zero_cap_breached_by_any_spend(self) -> None:
        ledger = build_ledger([rec("a", micro=1)], task_caps={"a": 0})
        self.assertTrue(ledger.tasks[0].over_cap)


class TestInvalidInputErrors(unittest.TestCase):
    def test_non_iterable_records_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "iterable"):
            build_ledger(42)  # type: ignore[arg-type]

    def test_string_records_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "iterable"):
            build_ledger("abc")  # type: ignore[arg-type]

    def test_mapping_records_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "iterable"):
            build_ledger(rec())  # type: ignore[arg-type]

    def test_bad_record_reports_index(self) -> None:
        with self.assertRaisesRegex(LedgerError, r"record 1: .*must be >= 0"):
            build_ledger([rec(), rec(micro=-3)])

    def test_non_mapping_item_reports_index(self) -> None:
        with self.assertRaisesRegex(LedgerError, r"record 0: record must be a mapping"):
            build_ledger([None])  # type: ignore[list-item]

    def test_task_caps_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(LedgerError, "task_caps must be a mapping"):
            build_ledger([], task_caps=[("a", 1)])  # type: ignore[arg-type]

    def test_negative_task_cap_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "cap for 'a' must be >= 0"):
            build_ledger([], task_caps={"a": -1})

    def test_float_task_cap_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be an int or None"):
            build_ledger([], task_caps={"a": 1.0})  # type: ignore[dict-item]

    def test_bool_task_cap_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be an int or None"):
            build_ledger([], task_caps={"a": True})  # type: ignore[dict-item]

    def test_blank_task_cap_key_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "task_id must be non-empty"):
            build_ledger([], task_caps={"": 1})

    def test_negative_daily_cap_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "cap for daily total must be >= 0"):
            build_ledger([], daily_cap=-1)

    def test_float_daily_cap_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be an int or None"):
            build_ledger([], daily_cap=2.5)  # type: ignore[arg-type]

    def test_bool_daily_cap_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be an int or None"):
            build_ledger([], daily_cap=False)  # type: ignore[arg-type]

    def test_ledger_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LedgerError, ValueError))

    def test_invalid_input_has_no_partial_result(self) -> None:
        with self.assertRaises(LedgerError):
            build_ledger([rec("a", micro=1), rec("b", day="bad")])


if __name__ == "__main__":
    unittest.main()
