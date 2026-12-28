import dataclasses
import datetime as dt
import unittest

from repo_ready.d28a_budget_ledger_185 import (
    MICRODOLLARS_PER_USD,
    CapBreach,
    DailyRollup,
    SpendRecord,
    TaskTotal,
    aggregate_by_task,
    coerce_record,
    daily_cap_breaches,
    daily_rollups,
    task_cap_breaches,
)

D1 = dt.date(2024, 1, 1)
D2 = dt.date(2024, 1, 2)


def rec(task, day, amount):
    return SpendRecord(task, day, amount)


class TestSpendRecord(unittest.TestCase):
    def test_valid_record(self):
        r = rec("a", D1, 5)
        self.assertEqual((r.task_id, r.day, r.microdollars), ("a", D1, 5))

    def test_zero_amount_allowed(self):
        self.assertEqual(rec("a", D1, 0).microdollars, 0)

    def test_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec("a", D1, 1).microdollars = 2

    def test_rejects_empty_task_id(self):
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "task_id"):
                    rec(bad, D1, 1)

    def test_rejects_non_string_task_id(self):
        with self.assertRaisesRegex(ValueError, "task_id"):
            SpendRecord(7, D1, 1)

    def test_rejects_non_date_day(self):
        with self.assertRaisesRegex(ValueError, "day must be a datetime.date"):
            SpendRecord("a", "2024-01-01", 1)

    def test_rejects_datetime_day(self):
        with self.assertRaisesRegex(ValueError, "day"):
            SpendRecord("a", dt.datetime(2024, 1, 1), 1)

    def test_rejects_float_amount(self):
        with self.assertRaisesRegex(ValueError, "microdollars must be an int"):
            rec("a", D1, 1.0)

    def test_rejects_bool_amount(self):
        with self.assertRaisesRegex(ValueError, "microdollars must be an int"):
            rec("a", D1, True)

    def test_rejects_negative_amount(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            rec("a", D1, -1)


class TestCoerceRecord(unittest.TestCase):
    def test_passthrough_spend_record(self):
        r = rec("a", D1, 3)
        self.assertIs(coerce_record(r), r)

    def test_mapping_with_date(self):
        self.assertEqual(
            coerce_record({"task_id": "a", "day": D1, "microdollars": 9}),
            rec("a", D1, 9),
        )

    def test_mapping_with_iso_string(self):
        self.assertEqual(
            coerce_record({"task_id": "a", "day": "2024-01-01", "microdollars": 9}),
            rec("a", D1, 9),
        )

    def test_rejects_bad_iso_string(self):
        for bad in ("2024-13-01", "01/01/2024", "", "2024-01-01T00:00"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "ISO date"):
                    coerce_record({"task_id": "a", "day": bad, "microdollars": 1})

    def test_rejects_datetime_in_mapping(self):
        with self.assertRaisesRegex(ValueError, "not a datetime"):
            coerce_record({"task_id": "a", "day": dt.datetime(2024, 1, 1), "microdollars": 1})

    def test_rejects_wrong_day_type(self):
        with self.assertRaisesRegex(ValueError, "day must be a date or ISO string"):
            coerce_record({"task_id": "a", "day": 20240101, "microdollars": 1})

    def test_rejects_non_mapping(self):
        for bad in (None, 5, ["a", D1, 1]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "SpendRecord or mapping"):
                    coerce_record(bad)

    def test_rejects_missing_keys(self):
        with self.assertRaisesRegex(ValueError, "missing keys: day, microdollars"):
            coerce_record({"task_id": "a"})

    def test_rejects_unknown_keys(self):
        with self.assertRaisesRegex(ValueError, "unknown keys: extra"):
            coerce_record({"task_id": "a", "day": D1, "microdollars": 1, "extra": 2})

    def test_rejects_non_string_task_in_mapping(self):
        with self.assertRaisesRegex(ValueError, "task_id"):
            coerce_record({"task_id": None, "day": D1, "microdollars": 1})

    def test_rejects_bad_amount_in_mapping(self):
        with self.assertRaisesRegex(ValueError, "microdollars"):
            coerce_record({"task_id": "a", "day": D1, "microdollars": "5"})


class TestAggregateByTask(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(aggregate_by_task([]), ())

    def test_sums_exact_integers_and_sorts(self):
        recs = [
            rec("b", D1, 10),
            rec("a", D1, 1),
            rec("b", D2, 2_000_000_000_000_000_001),
            rec("a", D2, 2),
        ]
        self.assertEqual(
            aggregate_by_task(recs),
            (
                TaskTotal("a", 3, 2),
                TaskTotal("b", 2_000_000_000_000_000_011, 2),
            ),
        )

    def test_accepts_mappings(self):
        out = aggregate_by_task([{"task_id": "x", "day": "2024-01-01", "microdollars": 4}])
        self.assertEqual(out, (TaskTotal("x", 4, 1),))

    def test_zero_amounts_count_as_records(self):
        self.assertEqual(
            aggregate_by_task([rec("x", D1, 0), rec("x", D1, 0)]),
            (TaskTotal("x", 0, 2),),
        )

    def test_order_independent(self):
        recs = [rec("a", D1, 1), rec("b", D2, 2), rec("a", D2, 3)]
        self.assertEqual(aggregate_by_task(recs), aggregate_by_task(list(reversed(recs))))

    def test_rejects_single_string_input(self):
        with self.assertRaisesRegex(ValueError, "not a single value"):
            aggregate_by_task("abc")

    def test_rejects_malformed_item(self):
        with self.assertRaises(ValueError):
            aggregate_by_task([rec("a", D1, 1), {"task_id": "a"}])


class TestDailyRollups(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(daily_rollups([]), ())

    def test_groups_by_day_sorted(self):
        recs = [rec("a", D2, 5), rec("b", D1, 7), rec("c", D2, 1)]
        self.assertEqual(
            daily_rollups(recs),
            (DailyRollup(D1, 7, 1), DailyRollup(D2, 6, 2)),
        )

    def test_mapping_iso_days_group_with_dates(self):
        recs = [
            {"task_id": "a", "day": "2024-01-01", "microdollars": 1},
            rec("b", D1, 2),
        ]
        self.assertEqual(daily_rollups(recs), (DailyRollup(D1, 3, 2),))

    def test_total_matches_task_total(self):
        recs = [rec("a", D1, 3), rec("b", D2, 4), rec("a", D2, 5)]
        self.assertEqual(
            sum(t.total_microdollars for t in aggregate_by_task(recs)),
            sum(d.total_microdollars for d in daily_rollups(recs)),
        )


class TestTaskCapBreaches(unittest.TestCase):
    def test_no_records_and_no_caps(self):
        self.assertEqual(task_cap_breaches([], {}), ())

    def test_no_records_with_cap_is_not_breach(self):
        self.assertEqual(task_cap_breaches([], {"a": 0}), ())

    def test_over_cap_flagged_with_excess(self):
        recs = [rec("a", D1, 60), rec("a", D2, 50)]
        self.assertEqual(
            task_cap_breaches(recs, {"a": 100}),
            (CapBreach("task", "a", 110, 100, 10),),
        )

    def test_exactly_at_cap_not_breach(self):
        self.assertEqual(task_cap_breaches([rec("a", D1, 100)], {"a": 100}), ())

    def test_one_microdollar_over_is_breach(self):
        self.assertEqual(
            task_cap_breaches([rec("a", D1, 101)], {"a": 100}),
            (CapBreach("task", "a", 101, 100, 1),),
        )

    def test_zero_cap_breached_by_any_spend(self):
        self.assertEqual(
            task_cap_breaches([rec("a", D1, 1)], {"a": 0}),
            (CapBreach("task", "a", 1, 0, 1),),
        )

    def test_uncapped_tasks_ignored_and_sorted(self):
        recs = [rec("z", D1, 500), rec("b", D1, 20), rec("a", D1, 20)]
        out = task_cap_breaches(recs, {"b": 10, "a": 10})
        self.assertEqual([b.subject for b in out], ["a", "b"])

    def test_rejects_bad_caps(self):
        with self.assertRaisesRegex(ValueError, "mapping"):
            task_cap_breaches([], [("a", 1)])
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            task_cap_breaches([], {"": 1})
        with self.assertRaisesRegex(ValueError, "non-negative"):
            task_cap_breaches([], {"a": -1})
        with self.assertRaisesRegex(ValueError, "must be an int"):
            task_cap_breaches([], {"a": 1.5})


class TestDailyCapBreaches(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(daily_cap_breaches([], 10), ())

    def test_flags_only_days_over_cap(self):
        recs = [rec("a", D1, 10), rec("b", D1, 1), rec("a", D2, 3)]
        self.assertEqual(
            daily_cap_breaches(recs, 10),
            (CapBreach("daily", "2024-01-01", 11, 10, 1),),
        )

    def test_exact_cap_not_breach(self):
        self.assertEqual(daily_cap_breaches([rec("a", D1, 10)], 10), ())

    def test_sorted_by_day(self):
        recs = [rec("a", D2, 20), rec("a", D1, 20)]
        out = daily_cap_breaches(recs, 5)
        self.assertEqual([b.subject for b in out], ["2024-01-01", "2024-01-02"])

    def test_rejects_bad_cap(self):
        for bad in (-1, 1.0, True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    daily_cap_breaches([], bad)


class TestConstants(unittest.TestCase):
    def test_usd_scale(self):
        self.assertEqual(MICRODOLLARS_PER_USD, 1_000_000)


if __name__ == "__main__":
    unittest.main()
