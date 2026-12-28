import dataclasses
import unittest

from repo_ready.d28a_budget_ledger_075 import (
    MICRODOLLARS_PER_USD,
    CapBreach,
    DailyRollup,
    LedgerError,
    SpendRecord,
    TaskTotal,
    aggregate_by_task,
    find_cap_breaches,
    parse_record,
    rollup_daily,
)


def rec(task: str = "t1", day: str = "2026-01-01", micro: int = 1) -> SpendRecord:
    return SpendRecord(task_id=task, day=day, microdollars=micro)


class TestSpendRecord(unittest.TestCase):
    def test_valid_record_fields(self) -> None:
        r = rec("alpha", "2024-02-29", 0)
        self.assertEqual((r.task_id, r.day, r.microdollars), ("alpha", "2024-02-29", 0))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec().microdollars = 5  # type: ignore[misc]

    def test_empty_task_id_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "task_id"):
            rec(task="")

    def test_whitespace_task_id_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "task_id"):
            rec(task=" t1")
        with self.assertRaisesRegex(LedgerError, "task_id"):
            rec(task="   ")

    def test_non_str_task_id_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "task_id must be a str"):
            rec(task=7)  # type: ignore[arg-type]

    def test_day_must_be_str(self) -> None:
        with self.assertRaisesRegex(LedgerError, "day must be a str"):
            rec(day=20260101)  # type: ignore[arg-type]

    def test_day_wrong_shape_rejected(self) -> None:
        for bad in ["2026/01/01", "2026-1-01", "20260101", "2026-01-01T00", ""]:
            with self.subTest(day=bad), self.assertRaisesRegex(LedgerError, "YYYY-MM-DD"):
                rec(day=bad)

    def test_day_invalid_calendar_date_rejected(self) -> None:
        for bad in ["2026-02-30", "2025-02-29", "2026-13-01"]:
            with self.subTest(day=bad), self.assertRaisesRegex(LedgerError, "valid calendar date"):
                rec(day=bad)

    def test_microdollars_boundaries(self) -> None:
        self.assertEqual(rec(micro=0).microdollars, 0)
        big = 10**30
        self.assertEqual(rec(micro=big).microdollars, big)

    def test_negative_microdollars_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be >= 0"):
            rec(micro=-1)

    def test_float_microdollars_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be an int, got float"):
            rec(micro=1.0)  # type: ignore[arg-type]

    def test_bool_microdollars_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be an int, got bool"):
            rec(micro=True)  # type: ignore[arg-type]

    def test_string_microdollars_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be an int, got str"):
            rec(micro="5")  # type: ignore[arg-type]

    def test_ledger_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LedgerError, ValueError))

    def test_usd_constant(self) -> None:
        self.assertEqual(MICRODOLLARS_PER_USD, 1_000_000)


class TestParseRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        r = parse_record({"task_id": "t1", "day": "2026-03-04", "microdollars": 12})
        self.assertEqual(r, SpendRecord("t1", "2026-03-04", 12))

    def test_missing_fields_named_sorted(self) -> None:
        with self.assertRaisesRegex(LedgerError, "missing fields: day, microdollars"):
            parse_record({"task_id": "t1"})

    def test_unknown_fields_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "unknown fields: currency"):
            parse_record({"task_id": "t1", "day": "2026-01-01", "microdollars": 1, "currency": "USD"})

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be a mapping"):
            parse_record(["t1"])  # type: ignore[arg-type]

    def test_field_validation_propagates(self) -> None:
        with self.assertRaisesRegex(LedgerError, "microdollars must be an int"):
            parse_record({"task_id": "t1", "day": "2026-01-01", "microdollars": 0.5})


class TestAggregateByTask(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(aggregate_by_task([]), ())

    def test_sums_exact_and_sorted(self) -> None:
        records = [
            rec("b", micro=3),
            rec("a", micro=10**18),
            rec("b", micro=4),
            rec("a", micro=1),
        ]
        self.assertEqual(
            aggregate_by_task(records),
            (
                TaskTotal("a", 10**18 + 1, 2),
                TaskTotal("b", 7, 2),
            ),
        )

    def test_zero_amounts_counted(self) -> None:
        self.assertEqual(aggregate_by_task([rec("z", micro=0)]), (TaskTotal("z", 0, 1),))

    def test_accepts_generator_and_does_not_mutate(self) -> None:
        source = [rec("a", micro=1)]
        result = aggregate_by_task(r for r in source)
        self.assertEqual(result, (TaskTotal("a", 1, 1),))
        self.assertEqual(source, [rec("a", micro=1)])

    def test_non_record_item_rejected_with_index(self) -> None:
        with self.assertRaisesRegex(LedgerError, r"records\[1\] must be a SpendRecord"):
            aggregate_by_task([rec(), {"task_id": "t1"}])  # type: ignore[list-item]

    def test_string_input_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "iterable of SpendRecord"):
            aggregate_by_task("abc")  # type: ignore[arg-type]

    def test_none_input_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "iterable of SpendRecord"):
            aggregate_by_task(None)  # type: ignore[arg-type]


class TestRollupDaily(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(rollup_daily([]), ())

    def test_sums_per_day_sorted(self) -> None:
        records = [
            rec("a", "2026-01-02", 5),
            rec("b", "2026-01-01", 2),
            rec("c", "2026-01-02", 6),
            rec("a", "2025-12-31", 0),
        ]
        self.assertEqual(
            rollup_daily(records),
            (
                DailyRollup("2025-12-31", 0, 1),
                DailyRollup("2026-01-01", 2, 1),
                DailyRollup("2026-01-02", 11, 2),
            ),
        )

    def test_rejects_non_records(self) -> None:
        with self.assertRaisesRegex(LedgerError, "records\\[0\\]"):
            rollup_daily(["x"])  # type: ignore[list-item]


class TestFindCapBreaches(unittest.TestCase):
    def test_no_caps_no_breaches(self) -> None:
        self.assertEqual(find_cap_breaches([rec(micro=10**9)]), ())

    def test_empty_records_no_breaches(self) -> None:
        self.assertEqual(find_cap_breaches([], task_caps={"t1": 0}, daily_cap=0), ())

    def test_task_equal_to_cap_is_not_breach(self) -> None:
        records = [rec("t1", micro=5), rec("t1", "2026-01-02", micro=5)]
        self.assertEqual(find_cap_breaches(records, task_caps={"t1": 10}), ())

    def test_task_one_over_cap_is_breach(self) -> None:
        records = [rec("t1", micro=5), rec("t1", "2026-01-02", micro=6)]
        self.assertEqual(
            find_cap_breaches(records, task_caps={"t1": 10}),
            (CapBreach("task", "t1", 11, 10),),
        )

    def test_excess_property(self) -> None:
        b = CapBreach("task", "t1", 11, 10)
        self.assertEqual(b.excess_microdollars, 1)

    def test_daily_cap_boundary_and_breach(self) -> None:
        records = [
            rec("a", "2026-01-01", 50),
            rec("b", "2026-01-01", 50),
            rec("a", "2026-01-02", 50),
            rec("b", "2026-01-02", 51),
        ]
        self.assertEqual(
            find_cap_breaches(records, daily_cap=100),
            (CapBreach("day", "2026-01-02", 101, 100),),
        )

    def test_zero_cap_breached_by_any_spend(self) -> None:
        self.assertEqual(
            find_cap_breaches([rec("t1", micro=1)], task_caps={"t1": 0}),
            (CapBreach("task", "t1", 1, 0),),
        )

    def test_cap_for_task_without_records_ignored(self) -> None:
        self.assertEqual(find_cap_breaches([rec("a", micro=1)], task_caps={"zzz": 0}), ())

    def test_ordering_day_before_task_then_by_key(self) -> None:
        records = [
            rec("b", "2026-01-02", 20),
            rec("a", "2026-01-02", 20),
            rec("a", "2026-01-01", 20),
        ]
        result = find_cap_breaches(records, task_caps={"a": 1, "b": 1}, daily_cap=10)
        self.assertEqual(
            [(b.scope, b.key) for b in result],
            [
                ("day", "2026-01-01"),
                ("day", "2026-01-02"),
                ("task", "a"),
                ("task", "b"),
            ],
        )

    def test_both_scopes_reported_independently(self) -> None:
        result = find_cap_breaches([rec("a", micro=7)], task_caps={"a": 5}, daily_cap=6)
        self.assertEqual(
            result,
            (CapBreach("day", "2026-01-01", 7, 6), CapBreach("task", "a", 7, 5)),
        )

    def test_negative_task_cap_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "task_caps\\['t1'\\] must be >= 0"):
            find_cap_breaches([rec()], task_caps={"t1": -1})

    def test_float_task_cap_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be an int"):
            find_cap_breaches([rec()], task_caps={"t1": 1.5})  # type: ignore[dict-item]

    def test_invalid_task_cap_key_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "task_id"):
            find_cap_breaches([rec()], task_caps={"": 1})

    def test_task_caps_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(LedgerError, "task_caps must be a mapping"):
            find_cap_breaches([rec()], task_caps=[("t1", 1)])  # type: ignore[arg-type]

    def test_negative_daily_cap_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "daily_cap must be >= 0"):
            find_cap_breaches([rec()], daily_cap=-1)

    def test_bool_daily_cap_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "daily_cap must be an int"):
            find_cap_breaches([rec()], daily_cap=True)  # type: ignore[arg-type]

    def test_inputs_not_mutated(self) -> None:
        caps = {"t1": 1}
        find_cap_breaches([rec(micro=2)], task_caps=caps, daily_cap=1)
        self.assertEqual(caps, {"t1": 1})


if __name__ == "__main__":
    unittest.main()
