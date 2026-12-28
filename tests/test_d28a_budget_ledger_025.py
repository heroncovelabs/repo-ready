import dataclasses
import unittest

from repo_ready.d28a_budget_ledger_025 import (
    MICRODOLLARS_PER_USD,
    BudgetLedgerError,
    CapBreach,
    DailyRollup,
    SpendRecord,
    TaskSpend,
    aggregate_by_task,
    cap_breaches,
    daily_cap_breaches,
    daily_rollups,
    format_microdollars,
    parse_record,
    parse_records,
)


def rec(task: str, day: str, amount: int) -> SpendRecord:
    return SpendRecord(task_id=task, day=day, amount_microdollars=amount)


def raw(**overrides):
    base = {"task_id": "t1", "day": "2024-01-01", "amount_microdollars": 5}
    base.update(overrides)
    return base


class TestConstants(unittest.TestCase):
    def test_microdollars_per_usd(self) -> None:
        self.assertEqual(MICRODOLLARS_PER_USD, 1_000_000)


class TestSpendRecordValidation(unittest.TestCase):
    def test_valid_record_fields(self) -> None:
        r = rec("task-a", "2024-02-29", 0)
        self.assertEqual(r.task_id, "task-a")
        self.assertEqual(r.day, "2024-02-29")
        self.assertEqual(r.amount_microdollars, 0)

    def test_is_frozen(self) -> None:
        r = rec("a", "2024-01-01", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.amount_microdollars = 2  # type: ignore[misc]

    def test_rejects_non_string_task_id(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "task_id must be a str"):
            rec(5, "2024-01-01", 1)  # type: ignore[arg-type]

    def test_rejects_empty_task_id(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "non-empty"):
            rec("   ", "2024-01-01", 1)

    def test_rejects_padded_task_id(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "whitespace"):
            rec(" a", "2024-01-01", 1)

    def test_rejects_non_string_day(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "day must be a str"):
            rec("a", 20240101, 1)  # type: ignore[arg-type]

    def test_rejects_wrong_day_shape(self) -> None:
        for day in ("2024/01/01", "2024-1-01", "20240101", "2024-01-01T00"):
            with self.subTest(day=day):
                with self.assertRaisesRegex(BudgetLedgerError, "YYYY-MM-DD"):
                    rec("a", day, 1)

    def test_rejects_impossible_calendar_day(self) -> None:
        for day in ("2023-02-29", "2024-13-01", "2024-00-10"):
            with self.subTest(day=day):
                with self.assertRaisesRegex(BudgetLedgerError, "invalid calendar day"):
                    rec("a", day, 1)

    def test_rejects_float_amount(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            rec("a", "2024-01-01", 1.5)  # type: ignore[arg-type]

    def test_rejects_bool_amount(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            rec("a", "2024-01-01", True)  # type: ignore[arg-type]

    def test_rejects_string_amount(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "must be an int"):
            rec("a", "2024-01-01", "5")  # type: ignore[arg-type]

    def test_rejects_negative_amount(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "non-negative"):
            rec("a", "2024-01-01", -1)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BudgetLedgerError, ValueError))


class TestParseRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        self.assertEqual(parse_record(raw()), rec("t1", "2024-01-01", 5))

    def test_accepts_zero_boundary(self) -> None:
        self.assertEqual(parse_record(raw(amount_microdollars=0)).amount_microdollars, 0)

    def test_rejects_non_mapping(self) -> None:
        for value in (None, ["t1"], "t1", 3):
            with self.subTest(value=value):
                with self.assertRaisesRegex(BudgetLedgerError, "must be a mapping"):
                    parse_record(value)

    def test_rejects_missing_keys(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "missing keys: day"):
            parse_record({"task_id": "t1", "amount_microdollars": 1})

    def test_rejects_unknown_keys(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "unknown keys: note"):
            parse_record(raw(note="x"))

    def test_propagates_field_errors(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "non-negative"):
            parse_record(raw(amount_microdollars=-3))


class TestParseRecords(unittest.TestCase):
    def test_happy_path_preserves_order(self) -> None:
        out = parse_records([raw(task_id="b"), raw(task_id="a")])
        self.assertEqual([r.task_id for r in out], ["b", "a"])

    def test_empty_input(self) -> None:
        self.assertEqual(parse_records([]), ())

    def test_error_names_failing_index(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "^record 1: "):
            parse_records([raw(), raw(amount_microdollars=1.0)])


class TestAggregateByTask(unittest.TestCase):
    def test_empty_input_yields_empty_tuple(self) -> None:
        self.assertEqual(aggregate_by_task([]), ())

    def test_sums_exactly_and_sorts_by_task(self) -> None:
        out = aggregate_by_task(
            [
                rec("b", "2024-01-02", 7),
                rec("a", "2024-01-01", 1),
                rec("b", "2024-01-01", 3),
                rec("a", "2024-01-03", 2),
            ]
        )
        self.assertEqual(
            out,
            (TaskSpend("a", 3), TaskSpend("b", 10)),
        )

    def test_large_sum_is_exact(self) -> None:
        big = 10**18
        out = aggregate_by_task([rec("a", "2024-01-01", big), rec("a", "2024-01-02", 1)])
        self.assertEqual(out[0].total_microdollars, big + 1)

    def test_zero_amounts_are_kept(self) -> None:
        self.assertEqual(
            aggregate_by_task([rec("a", "2024-01-01", 0)]),
            (TaskSpend("a", 0),),
        )

    def test_rejects_non_record_items(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "expected SpendRecord"):
            aggregate_by_task([raw()])  # type: ignore[list-item]

    def test_rejects_record_mutated_after_construction(self) -> None:
        r = rec("a", "2024-01-01", 1)
        object.__setattr__(r, "amount_microdollars", -1)
        with self.assertRaisesRegex(BudgetLedgerError, "^record 0: .*non-negative"):
            aggregate_by_task([r])


class TestDailyRollups(unittest.TestCase):
    def test_empty_input_yields_empty_tuple(self) -> None:
        self.assertEqual(daily_rollups([]), ())

    def test_groups_by_day_sorted(self) -> None:
        out = daily_rollups(
            [
                rec("b", "2024-01-02", 4),
                rec("a", "2024-01-01", 1),
                rec("a", "2024-01-02", 2),
                rec("b", "2024-01-01", 8),
            ]
        )
        self.assertEqual(
            out,
            (
                DailyRollup(
                    day="2024-01-01",
                    total_microdollars=9,
                    by_task=(TaskSpend("a", 1), TaskSpend("b", 8)),
                ),
                DailyRollup(
                    day="2024-01-02",
                    total_microdollars=6,
                    by_task=(TaskSpend("a", 2), TaskSpend("b", 4)),
                ),
            ),
        )

    def test_same_task_same_day_is_merged(self) -> None:
        out = daily_rollups([rec("a", "2024-01-01", 2), rec("a", "2024-01-01", 3)])
        self.assertEqual(out[0].by_task, (TaskSpend("a", 5),))
        self.assertEqual(out[0].total_microdollars, 5)

    def test_rollup_total_equals_sum_of_tasks(self) -> None:
        out = daily_rollups([rec("a", "2024-03-01", 10**12), rec("b", "2024-03-01", 1)])
        self.assertEqual(out[0].total_microdollars, 10**12 + 1)


class TestCapBreaches(unittest.TestCase):
    def test_no_caps_no_breaches(self) -> None:
        self.assertEqual(cap_breaches([rec("a", "2024-01-01", 99)], {}), ())

    def test_empty_records_no_breaches(self) -> None:
        self.assertEqual(cap_breaches([], {"a": 1}), ())

    def test_flags_over_cap_with_difference(self) -> None:
        out = cap_breaches(
            [rec("a", "2024-01-01", 60), rec("a", "2024-01-02", 60)],
            {"a": 100},
        )
        self.assertEqual(
            out,
            (CapBreach("a", None, 120, 100, 20),),
        )

    def test_equal_to_cap_is_not_a_breach(self) -> None:
        self.assertEqual(cap_breaches([rec("a", "2024-01-01", 100)], {"a": 100}), ())

    def test_zero_cap_with_zero_spend_is_not_a_breach(self) -> None:
        self.assertEqual(cap_breaches([rec("a", "2024-01-01", 0)], {"a": 0}), ())

    def test_zero_cap_with_any_spend_is_breach(self) -> None:
        out = cap_breaches([rec("a", "2024-01-01", 1)], {"a": 0})
        self.assertEqual(out[0].over_microdollars, 1)

    def test_tasks_without_cap_are_ignored(self) -> None:
        out = cap_breaches(
            [rec("a", "2024-01-01", 500), rec("b", "2024-01-01", 500)],
            {"b": 100},
        )
        self.assertEqual([b.task_id for b in out], ["b"])

    def test_output_sorted_by_task(self) -> None:
        out = cap_breaches(
            [rec("z", "2024-01-01", 5), rec("m", "2024-01-01", 5)],
            {"z": 1, "m": 1},
        )
        self.assertEqual([b.task_id for b in out], ["m", "z"])

    def test_rejects_non_mapping_caps(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "caps must be a mapping"):
            cap_breaches([], [("a", 1)])  # type: ignore[arg-type]

    def test_rejects_bad_cap_value(self) -> None:
        for cap in (1.0, True, -1, "10"):
            with self.subTest(cap=cap):
                with self.assertRaises(BudgetLedgerError):
                    cap_breaches([], {"a": cap})  # type: ignore[dict-item]

    def test_rejects_bad_cap_key(self) -> None:
        with self.assertRaisesRegex(BudgetLedgerError, "task_id must be"):
            cap_breaches([], {"": 1})


class TestDailyCapBreaches(unittest.TestCase):
    def test_flags_each_over_day(self) -> None:
        out = daily_cap_breaches(
            [
                rec("a", "2024-01-02", 30),
                rec("a", "2024-01-01", 5),
                rec("a", "2024-01-01", 6),
                rec("b", "2024-01-01", 999),
            ],
            {"a": 10},
        )
        self.assertEqual(
            out,
            (
                CapBreach("a", "2024-01-01", 11, 10, 1),
                CapBreach("a", "2024-01-02", 30, 10, 20),
            ),
        )

    def test_total_over_days_is_not_a_daily_breach(self) -> None:
        out = daily_cap_breaches(
            [rec("a", "2024-01-01", 6), rec("a", "2024-01-02", 6)],
            {"a": 10},
        )
        self.assertEqual(out, ())

    def test_daily_equal_to_cap_is_not_a_breach(self) -> None:
        self.assertEqual(
            daily_cap_breaches([rec("a", "2024-01-01", 10)], {"a": 10}), ()
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(daily_cap_breaches([], {"a": 1}), ())
        self.assertEqual(daily_cap_breaches([rec("a", "2024-01-01", 5)], {}), ())

    def test_output_sorted_by_day_then_task(self) -> None:
        out = daily_cap_breaches(
            [
                rec("b", "2024-01-02", 5),
                rec("a", "2024-01-02", 5),
                rec("a", "2024-01-01", 5),
            ],
            {"a": 1, "b": 1},
        )
        self.assertEqual(
            [(b.day, b.task_id) for b in out],
            [("2024-01-01", "a"), ("2024-01-02", "a"), ("2024-01-02", "b")],
        )

    def test_rejects_bad_caps(self) -> None:
        with self.assertRaises(BudgetLedgerError):
            daily_cap_breaches([], {"a": -5})


class TestFormatMicrodollars(unittest.TestCase):
    def test_formats_exact_usd(self) -> None:
        self.assertEqual(format_microdollars(0), "$0.000000")
        self.assertEqual(format_microdollars(1), "$0.000001")
        self.assertEqual(format_microdollars(1_500_000), "$1.500000")
        self.assertEqual(format_microdollars(10**12), "$1000000.000000")

    def test_rejects_invalid_amounts(self) -> None:
        for amount in (-1, 1.0, True, None):
            with self.subTest(amount=amount):
                with self.assertRaises(BudgetLedgerError):
                    format_microdollars(amount)  # type: ignore[arg-type]


class TestDeterminism(unittest.TestCase):
    def test_output_independent_of_input_order(self) -> None:
        records = [
            rec("a", "2024-01-01", 3),
            rec("b", "2024-01-01", 4),
            rec("a", "2024-01-02", 5),
        ]
        self.assertEqual(aggregate_by_task(records), aggregate_by_task(reversed(records)))
        self.assertEqual(daily_rollups(records), daily_rollups(list(reversed(records))))

    def test_inputs_not_mutated(self) -> None:
        records = [rec("a", "2024-01-01", 3)]
        before = list(records)
        aggregate_by_task(records)
        daily_rollups(records)
        self.assertEqual(records, before)


if __name__ == "__main__":
    unittest.main()
