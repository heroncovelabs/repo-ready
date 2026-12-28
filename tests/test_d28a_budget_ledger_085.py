import dataclasses
import unittest

from repo_ready.d28a_budget_ledger_085 import (
    MAX_MICRODOLLARS,
    MAX_TASK_ID_LENGTH,
    CapBreach,
    DailyTotal,
    SpendRecord,
    aggregate_task_totals,
    daily_rollup,
    find_cap_breaches,
)


def rec(task: str = "t1", day: str = "2024-01-01", micro: int = 1) -> SpendRecord:
    return SpendRecord(task, day, micro)


class TestSpendRecordValidation(unittest.TestCase):
    def test_valid_record_is_frozen(self) -> None:
        r = rec()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.microdollars = 5  # type: ignore[misc]

    def test_rejects_non_str_task_id(self) -> None:
        with self.assertRaises(TypeError):
            SpendRecord(7, "2024-01-01", 1)  # type: ignore[arg-type]

    def test_rejects_empty_task_id(self) -> None:
        with self.assertRaises(ValueError):
            rec(task="")

    def test_rejects_whitespace_padded_task_id(self) -> None:
        with self.assertRaises(ValueError):
            rec(task=" t1")

    def test_rejects_control_characters_in_task_id(self) -> None:
        with self.assertRaises(ValueError):
            rec(task="t\n1")

    def test_rejects_overlong_task_id(self) -> None:
        with self.assertRaises(ValueError):
            rec(task="x" * (MAX_TASK_ID_LENGTH + 1))

    def test_accepts_max_length_task_id(self) -> None:
        self.assertEqual(len(rec(task="x" * MAX_TASK_ID_LENGTH).task_id), MAX_TASK_ID_LENGTH)

    def test_rejects_non_str_day(self) -> None:
        with self.assertRaises(TypeError):
            SpendRecord("t1", 20240101, 1)  # type: ignore[arg-type]

    def test_rejects_malformed_day_format(self) -> None:
        for day in ("2024/01/01", "2024-1-01", "24-01-01", " 2024-01-01", "2024-01-01T00"):
            with self.subTest(day=day):
                with self.assertRaises(ValueError):
                    rec(day=day)

    def test_rejects_impossible_calendar_day(self) -> None:
        with self.assertRaises(ValueError):
            rec(day="2024-02-30")

    def test_accepts_leap_day(self) -> None:
        self.assertEqual(rec(day="2024-02-29").day, "2024-02-29")

    def test_rejects_bool_microdollars(self) -> None:
        with self.assertRaises(TypeError):
            rec(micro=True)  # type: ignore[arg-type]

    def test_rejects_float_microdollars(self) -> None:
        with self.assertRaises(TypeError):
            rec(micro=1.5)  # type: ignore[arg-type]

    def test_rejects_negative_microdollars(self) -> None:
        with self.assertRaises(ValueError):
            rec(micro=-1)

    def test_rejects_microdollars_above_max(self) -> None:
        with self.assertRaises(ValueError):
            rec(micro=MAX_MICRODOLLARS + 1)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_records_aggregate_to_empty_tuple(self) -> None:
        self.assertEqual(aggregate_task_totals([]), ())

    def test_empty_records_roll_up_to_empty_tuple(self) -> None:
        self.assertEqual(daily_rollup([]), ())

    def test_empty_records_have_no_breaches(self) -> None:
        self.assertEqual(find_cap_breaches([], {"t1": 0}, daily_cap=0), ())

    def test_generator_input_is_accepted(self) -> None:
        self.assertEqual(aggregate_task_totals(r for r in [rec(micro=3)]), (("t1", 3),))

    def test_no_caps_means_no_breaches(self) -> None:
        self.assertEqual(find_cap_breaches([rec(micro=10**9)]), ())


class TestBoundaryValues(unittest.TestCase):
    def test_zero_amount_is_allowed_and_counted(self) -> None:
        self.assertEqual(aggregate_task_totals([rec(micro=0)]), (("t1", 0),))
        self.assertEqual(daily_rollup([rec(micro=0)])[0].record_count, 1)

    def test_max_amount_sums_exactly(self) -> None:
        out = aggregate_task_totals([rec(micro=MAX_MICRODOLLARS), rec(micro=MAX_MICRODOLLARS)])
        self.assertEqual(out, (("t1", 2 * MAX_MICRODOLLARS),))

    def test_total_equal_to_task_cap_is_not_breach(self) -> None:
        self.assertEqual(find_cap_breaches([rec(micro=5)], {"t1": 5}), ())

    def test_total_one_over_task_cap_is_breach(self) -> None:
        out = find_cap_breaches([rec(micro=6)], {"t1": 5})
        self.assertEqual(out, (CapBreach("task", "t1", 6, 5, 1),))

    def test_total_equal_to_daily_cap_is_not_breach(self) -> None:
        self.assertEqual(find_cap_breaches([rec(micro=5)], daily_cap=5), ())

    def test_zero_cap_breached_by_any_spend(self) -> None:
        out = find_cap_breaches([rec(micro=1)], {"t1": 0})
        self.assertEqual(out[0].excess, 1)

    def test_sub_microdollar_precision_is_exact(self) -> None:
        # 0.1 USD + 0.2 USD would drift in floats; integer microdollars do not.
        out = aggregate_task_totals([rec(micro=100_000), rec(micro=200_000)])
        self.assertEqual(out, (("t1", 300_000),))


class TestMalformedInputs(unittest.TestCase):
    def test_non_iterable_records_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_task_totals(5)  # type: ignore[arg-type]

    def test_string_records_rejected(self) -> None:
        with self.assertRaises(TypeError):
            daily_rollup("abc")  # type: ignore[arg-type]

    def test_non_record_item_rejected_with_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"records\[1\]"):
            aggregate_task_totals([rec(), {"task_id": "t1"}])  # type: ignore[list-item]

    def test_non_record_item_rejected_by_daily_rollup(self) -> None:
        with self.assertRaises(TypeError):
            daily_rollup([None])  # type: ignore[list-item]

    def test_non_mapping_task_caps_rejected(self) -> None:
        with self.assertRaises(TypeError):
            find_cap_breaches([rec()], task_caps=[("t1", 1)])  # type: ignore[arg-type]

    def test_invalid_task_cap_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            find_cap_breaches([rec()], {"t1": 1.0})  # type: ignore[dict-item]

    def test_negative_task_cap_rejected(self) -> None:
        with self.assertRaises(ValueError):
            find_cap_breaches([rec()], {"t1": -1})

    def test_invalid_task_cap_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            find_cap_breaches([rec()], {"": 1})

    def test_invalid_daily_cap_rejected(self) -> None:
        with self.assertRaises(TypeError):
            find_cap_breaches([rec()], daily_cap=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            find_cap_breaches([rec()], daily_cap=-5)

    def test_daily_total_rejects_zero_record_count(self) -> None:
        with self.assertRaises(ValueError):
            DailyTotal("2024-01-01", 0, 0)

    def test_daily_total_rejects_non_int_record_count(self) -> None:
        with self.assertRaises(TypeError):
            DailyTotal("2024-01-01", 0, 1.0)  # type: ignore[arg-type]


class TestDeterministicOrdering(unittest.TestCase):
    def test_task_totals_sorted_by_task_id_regardless_of_input_order(self) -> None:
        a = [rec("b", micro=1), rec("a", micro=2), rec("c", micro=3)]
        b = list(reversed(a))
        expected = (("a", 2), ("b", 1), ("c", 3))
        self.assertEqual(aggregate_task_totals(a), expected)
        self.assertEqual(aggregate_task_totals(b), expected)

    def test_daily_rollup_sorted_by_day(self) -> None:
        out = daily_rollup([rec(day="2024-03-01"), rec(day="2024-01-09"), rec(day="2024-01-10")])
        self.assertEqual([d.day for d in out], ["2024-01-09", "2024-01-10", "2024-03-01"])

    def test_daily_rollup_sorts_lexically_equal_to_chronologically(self) -> None:
        out = daily_rollup([rec(day="2024-12-31"), rec(day="2024-02-29")])
        self.assertEqual([d.day for d in out], ["2024-02-29", "2024-12-31"])

    def test_output_is_identical_across_repeated_calls(self) -> None:
        records = [rec("x", "2024-05-05", 7), rec("y", "2024-05-04", 9), rec("x", "2024-05-04", 1)]
        self.assertEqual(aggregate_task_totals(records), aggregate_task_totals(records))
        self.assertEqual(daily_rollup(records), daily_rollup(records))
        self.assertEqual(
            find_cap_breaches(records, {"x": 1, "y": 1}, daily_cap=1),
            find_cap_breaches(records, {"x": 1, "y": 1}, daily_cap=1),
        )

    def test_breaches_sorted_daily_first_then_by_key(self) -> None:
        records = [
            rec("b", "2024-01-02", 10),
            rec("a", "2024-01-01", 10),
            rec("a", "2024-01-02", 10),
        ]
        out = find_cap_breaches(records, {"b": 1, "a": 1}, daily_cap=5)
        self.assertEqual(
            [(b.kind, b.key) for b in out],
            [("daily", "2024-01-01"), ("daily", "2024-01-02"), ("task", "a"), ("task", "b")],
        )


class TestHappyPaths(unittest.TestCase):
    RECORDS = [
        rec("alpha", "2024-01-01", 1_500_000),
        rec("beta", "2024-01-01", 250_000),
        rec("alpha", "2024-01-02", 2_000_000),
        rec("alpha", "2024-01-02", 500_000),
    ]

    def test_aggregate_task_totals(self) -> None:
        self.assertEqual(
            aggregate_task_totals(self.RECORDS),
            (("alpha", 4_000_000), ("beta", 250_000)),
        )

    def test_daily_rollup_totals_and_counts(self) -> None:
        self.assertEqual(
            daily_rollup(self.RECORDS),
            (
                DailyTotal("2024-01-01", 1_750_000, 2),
                DailyTotal("2024-01-02", 2_500_000, 2),
            ),
        )

    def test_daily_cap_breach_per_day(self) -> None:
        out = find_cap_breaches(self.RECORDS, daily_cap=2_000_000)
        self.assertEqual(out, (CapBreach("daily", "2024-01-02", 2_500_000, 2_000_000, 500_000),))

    def test_task_cap_breach(self) -> None:
        out = find_cap_breaches(self.RECORDS, {"alpha": 3_000_000, "beta": 1_000_000})
        self.assertEqual(out, (CapBreach("task", "alpha", 4_000_000, 3_000_000, 1_000_000),))

    def test_unlisted_tasks_are_not_checked(self) -> None:
        self.assertEqual(find_cap_breaches(self.RECORDS, {"gamma": 0}), ())

    def test_cap_breach_is_frozen_dataclass(self) -> None:
        b = CapBreach("task", "t1", 2, 1, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            b.excess = 0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
