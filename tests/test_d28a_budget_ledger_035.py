import dataclasses
import unittest

from repo_ready.d28a_budget_ledger_035 import (
    MICRODOLLARS_PER_USD,
    DailyTotal,
    LedgerError,
    SpendRecord,
    TaskTotal,
    aggregate_by_day,
    aggregate_by_task,
    parse_spend_record,
)


def rec(task: str = "t1", day: str = "2026-01-01", micro: int = 1) -> SpendRecord:
    return SpendRecord(task_id=task, day=day, microdollars=micro)


class TestParseSpendRecord(unittest.TestCase):
    def test_happy_path_builds_record(self) -> None:
        r = parse_spend_record({"task_id": "a", "day": "2026-03-04", "microdollars": 5})
        self.assertEqual(r, SpendRecord("a", "2026-03-04", 5))

    def test_zero_microdollars_is_allowed(self) -> None:
        self.assertEqual(rec(micro=0).microdollars, 0)

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be a mapping"):
            parse_spend_record(["a"])  # type: ignore[arg-type]

    def test_missing_keys_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "missing keys"):
            parse_spend_record({"task_id": "a", "day": "2026-01-01"})  # type: ignore[typeddict-item]

    def test_unknown_keys_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "unknown keys"):
            parse_spend_record(
                {"task_id": "a", "day": "2026-01-01", "microdollars": 1, "usd": 1}
            )

    def test_float_microdollars_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "microdollars must be an int"):
            parse_spend_record({"task_id": "a", "day": "2026-01-01", "microdollars": 1.5})

    def test_bool_microdollars_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "microdollars must be an int"):
            parse_spend_record({"task_id": "a", "day": "2026-01-01", "microdollars": True})

    def test_negative_microdollars_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "non-negative"):
            parse_spend_record({"task_id": "a", "day": "2026-01-01", "microdollars": -1})

    def test_empty_task_id_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "non-empty"):
            parse_spend_record({"task_id": "  ", "day": "2026-01-01", "microdollars": 1})

    def test_non_string_task_id_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "task_id must be a string"):
            parse_spend_record({"task_id": 7, "day": "2026-01-01", "microdollars": 1})

    def test_bad_day_format_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "YYYY-MM-DD"):
            parse_spend_record({"task_id": "a", "day": "2026-1-01", "microdollars": 1})

    def test_impossible_calendar_date_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "not a valid calendar date"):
            parse_spend_record({"task_id": "a", "day": "2026-02-30", "microdollars": 1})

    def test_non_string_day_rejected(self) -> None:
        with self.assertRaisesRegex(LedgerError, "day must be a string"):
            parse_spend_record({"task_id": "a", "day": 20260101, "microdollars": 1})

    def test_direct_construction_is_validated(self) -> None:
        with self.assertRaises(LedgerError):
            SpendRecord("a", "2026-01-01", -3)

    def test_record_is_frozen(self) -> None:
        r = rec()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.microdollars = 9  # type: ignore[misc]


class TestAggregateByTask(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(aggregate_by_task([]), ())

    def test_sums_per_task_sorted_by_task_id(self) -> None:
        out = aggregate_by_task([rec("b", micro=2), rec("a", micro=3), rec("b", micro=5)])
        self.assertEqual(
            out,
            (
                TaskTotal("a", 3, None, False),
                TaskTotal("b", 7, None, False),
            ),
        )

    def test_exact_integer_sum_beyond_float_precision(self) -> None:
        big = 2**53
        out = aggregate_by_task([rec(micro=big), rec(micro=1), rec(micro=1)])
        self.assertEqual(out[0].microdollars, big + 2)
        self.assertIsInstance(out[0].microdollars, int)

    def test_cap_equal_to_total_is_not_breached(self) -> None:
        out = aggregate_by_task([rec(micro=10)], caps={"t1": 10})
        self.assertEqual(out[0].cap_microdollars, 10)
        self.assertFalse(out[0].breached)

    def test_cap_exceeded_by_one_microdollar_is_breached(self) -> None:
        out = aggregate_by_task([rec(micro=11)], caps={"t1": 10})
        self.assertTrue(out[0].breached)

    def test_task_without_cap_never_breached(self) -> None:
        out = aggregate_by_task([rec("a", micro=10**12), rec("b", micro=1)], caps={"b": 0})
        by_id = {t.task_id: t for t in out}
        self.assertFalse(by_id["a"].breached)
        self.assertIsNone(by_id["a"].cap_microdollars)
        self.assertTrue(by_id["b"].breached)

    def test_zero_cap_with_zero_spend_not_breached(self) -> None:
        out = aggregate_by_task([rec(micro=0)], caps={"t1": 0})
        self.assertFalse(out[0].breached)

    def test_cap_for_task_without_records_is_ignored(self) -> None:
        self.assertEqual(aggregate_by_task([], caps={"ghost": 1}), ())

    def test_inputs_not_mutated(self) -> None:
        records = [rec("b", micro=2), rec("a", micro=1)]
        caps = {"a": 5}
        snapshot = list(records)
        aggregate_by_task(records, caps=caps)
        self.assertEqual(records, snapshot)
        self.assertEqual(caps, {"a": 5})

    def test_rejects_non_record_items(self) -> None:
        with self.assertRaisesRegex(LedgerError, r"records\[1\] must be a SpendRecord"):
            aggregate_by_task([rec(), {"task_id": "a"}])  # type: ignore[list-item]

    def test_rejects_string_as_records(self) -> None:
        with self.assertRaisesRegex(LedgerError, "not a string or mapping"):
            aggregate_by_task("abc")  # type: ignore[arg-type]

    def test_rejects_non_mapping_caps(self) -> None:
        with self.assertRaisesRegex(LedgerError, "caps must be a mapping"):
            aggregate_by_task([], caps=[("a", 1)])  # type: ignore[arg-type]

    def test_rejects_negative_cap(self) -> None:
        with self.assertRaisesRegex(LedgerError, "cap for task 'a' must be non-negative"):
            aggregate_by_task([], caps={"a": -1})

    def test_rejects_float_cap(self) -> None:
        with self.assertRaisesRegex(LedgerError, "must be an int"):
            aggregate_by_task([], caps={"a": 1.0})  # type: ignore[dict-item]

    def test_rejects_blank_cap_task_id(self) -> None:
        with self.assertRaisesRegex(LedgerError, "non-empty"):
            aggregate_by_task([], caps={" ": 1})


class TestAggregateByDay(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(aggregate_by_day([]), ())

    def test_daily_rollup_sorted_by_day(self) -> None:
        out = aggregate_by_day(
            [
                rec("a", "2026-01-02", 4),
                rec("b", "2026-01-01", 1),
                rec("c", "2026-01-02", 6),
            ]
        )
        self.assertEqual(
            out,
            (
                DailyTotal("2026-01-01", 1, None, False),
                DailyTotal("2026-01-02", 10, None, False),
            ),
        )

    def test_daily_cap_equal_not_breached_and_exceeded_breached(self) -> None:
        out = aggregate_by_day(
            [rec(day="2026-01-01", micro=5), rec(day="2026-01-02", micro=6)],
            daily_cap=5,
        )
        self.assertFalse(out[0].breached)
        self.assertTrue(out[1].breached)
        self.assertEqual(out[1].cap_microdollars, 5)

    def test_no_cap_means_never_breached(self) -> None:
        out = aggregate_by_day([rec(micro=10**15)])
        self.assertIsNone(out[0].cap_microdollars)
        self.assertFalse(out[0].breached)

    def test_daily_rollup_exact_with_usd_scale(self) -> None:
        out = aggregate_by_day([rec(micro=MICRODOLLARS_PER_USD * 3 + 1)] * 2)
        self.assertEqual(out[0].microdollars, 6 * MICRODOLLARS_PER_USD + 2)

    def test_rejects_negative_daily_cap(self) -> None:
        with self.assertRaisesRegex(LedgerError, "daily_cap must be non-negative"):
            aggregate_by_day([], daily_cap=-1)

    def test_rejects_bool_daily_cap(self) -> None:
        with self.assertRaisesRegex(LedgerError, "daily_cap must be an int"):
            aggregate_by_day([], daily_cap=True)  # type: ignore[arg-type]

    def test_rejects_non_record_items(self) -> None:
        with self.assertRaisesRegex(LedgerError, "records\\[0\\] must be a SpendRecord"):
            aggregate_by_day([("t1", "2026-01-01", 1)])  # type: ignore[list-item]

    def test_daily_total_is_frozen(self) -> None:
        out = aggregate_by_day([rec()])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            out[0].microdollars = 0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
