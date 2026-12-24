import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_d10 import (
    Artifact,
    RetentionError,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 10) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size)


def names(artifacts) -> list[str]:
    return [a.name for a in artifacts]


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_recent_hour(self) -> None:
        items = [
            art("h0a", datetime(2026, 12, 1, 12, 30, tzinfo=UTC)),
            art("h0b", datetime(2026, 12, 1, 12, 10, tzinfo=UTC)),
            art("h1", datetime(2026, 12, 1, 11, 0, tzinfo=UTC)),
            art("h2", datetime(2026, 12, 1, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2))
        self.assertEqual(names(plan.keep), ["h0a", "h1"])
        self.assertEqual(names(plan.prune), ["h0b", "h2"])

    def test_daily_keeps_newest_per_utc_day(self) -> None:
        items = [
            art("d1a", datetime(2026, 12, 3, 23, 0, tzinfo=UTC)),
            art("d1b", datetime(2026, 12, 3, 1, 0, tzinfo=UTC)),
            art("d2", datetime(2026, 12, 2, 5, 0, tzinfo=UTC)),
            art("d3", datetime(2026, 12, 1, 5, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), ["d1a", "d2"])
        self.assertEqual(names(plan.prune), ["d1b", "d3"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        # 2026-12-06 is a Sunday (end of ISO week 49); 2026-12-07 is Monday (week 50).
        items = [
            art("mon_w50", datetime(2026, 12, 7, 0, 30, tzinfo=UTC)),
            art("sun_w49", datetime(2026, 12, 6, 23, 59, tzinfo=UTC)),
            art("mon_w49", datetime(2026, 11, 30, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2))
        self.assertEqual(names(plan.keep), ["mon_w50", "sun_w49"])
        self.assertEqual(names(plan.prune), ["mon_w49"])

    def test_monthly_keeps_newest_per_calendar_month(self) -> None:
        items = [
            art("dec_end", datetime(2026, 12, 31, 23, 59, tzinfo=UTC)),
            art("dec_start", datetime(2026, 12, 1, 0, 0, tzinfo=UTC)),
            art("nov", datetime(2026, 11, 30, 23, 59, tzinfo=UTC)),
            art("oct", datetime(2026, 10, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), ["dec_end", "nov"])
        self.assertEqual(names(plan.prune), ["dec_start", "oct"])

    def test_year_boundary_is_a_new_month_and_day(self) -> None:
        items = [
            art("new", datetime(2027, 1, 1, 0, 5, tzinfo=UTC)),
            art("old", datetime(2026, 12, 31, 23, 55, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, daily=2, monthly=2))
        self.assertEqual(names(plan.keep), ["new", "old"])
        self.assertEqual(plan.prune, ())

    def test_union_of_rules_keeps_artifact_once(self) -> None:
        items = [art("a", BASE), art("b", BASE - timedelta(hours=1))]
        plan = plan_retention(items, RetentionPolicy(hourly=2, daily=1, weekly=1, monthly=1))
        self.assertEqual(names(plan.keep), ["a", "b"])
        self.assertEqual(len(plan.keep), 2)

    def test_empty_input_gives_empty_plan(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.protected, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_zero_counts_prune_everything_unprotected(self) -> None:
        items = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), ["a", "b"])

    def test_plan_is_sorted_newest_first_regardless_of_input_order(self) -> None:
        items = [
            art("old", BASE - timedelta(days=3)),
            art("new", BASE),
            art("mid", BASE - timedelta(days=1)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), ["new"])
        self.assertEqual(names(plan.prune), ["mid", "old"])


class TestTimezones(unittest.TestCase):
    def test_non_utc_offsets_are_normalised_before_bucketing(self) -> None:
        plus_nine = timezone(timedelta(hours=9))
        # 2026-12-02 08:00 at +09:00 is 2026-12-01 23:00 UTC -> UTC day Dec 1.
        items = [
            art("jst", datetime(2026, 12, 2, 8, 0, tzinfo=plus_nine)),
            art("utc_dec1", datetime(2026, 12, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), ["jst"])
        self.assertEqual(names(plan.prune), ["utc_dec1"])

    def test_ordering_uses_absolute_time_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 10:00 at -05:00 is 15:00 UTC, later than 12:00 UTC.
        items = [
            art("later_utc", datetime(2026, 12, 1, 12, 0, tzinfo=UTC)),
            art("later_abs", datetime(2026, 12, 1, 10, 0, tzinfo=minus_five)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=1))
        self.assertEqual(names(plan.keep), ["later_abs"])

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention([Artifact("x", datetime(2026, 12, 1, 12, 0))], RetentionPolicy())

    def test_non_datetime_timestamp_is_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention([Artifact("x", "2026-12-01")], RetentionPolicy())  # type: ignore[arg-type]


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary_splits_buckets(self) -> None:
        items = [
            art("hh59", datetime(2026, 12, 1, 10, 59, 59, tzinfo=UTC)),
            art("hh00", datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=1))
        self.assertEqual(names(plan.keep), ["hh59"])
        self.assertEqual(names(plan.prune), ["hh00"])

    def test_day_boundary_at_midnight_utc(self) -> None:
        items = [
            art("day2", datetime(2026, 12, 2, 0, 0, tzinfo=UTC)),
            art("day1", datetime(2026, 12, 1, 23, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), ["day2", "day1"])

    def test_leap_day_is_its_own_month_bucket(self) -> None:
        items = [
            art("mar", datetime(2028, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb29", datetime(2028, 2, 29, 23, 0, tzinfo=UTC)),
            art("feb1", datetime(2028, 2, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), ["mar", "feb29"])
        self.assertEqual(names(plan.prune), ["feb1"])

    def test_iso_week_across_new_year(self) -> None:
        # 2027-01-01 (Friday) belongs to ISO week 53 of 2026, same as 2026-12-28.
        items = [
            art("jan1", datetime(2027, 1, 1, 0, 0, tzinfo=UTC)),
            art("dec28", datetime(2026, 12, 28, 0, 0, tzinfo=UTC)),
            art("dec21", datetime(2026, 12, 21, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2))
        self.assertEqual(names(plan.keep), ["jan1", "dec21"])
        self.assertEqual(names(plan.prune), ["dec28"])


class TestProtection(unittest.TestCase):
    def test_pinned_artifact_kept_with_zero_counts(self) -> None:
        items = [art("a", BASE), art("pin", BASE - timedelta(days=400))]
        plan = plan_retention(items, RetentionPolicy(), pinned=["pin"])
        self.assertEqual(names(plan.keep), ["pin"])
        self.assertEqual(names(plan.prune), ["a"])
        self.assertEqual(names(plan.protected), ["pin"])

    def test_pinned_artifact_does_not_block_bucket_selection(self) -> None:
        items = [art("new", BASE), art("pin", BASE - timedelta(days=5))]
        plan = plan_retention(items, RetentionPolicy(daily=1), pinned=["pin"])
        self.assertEqual(names(plan.keep), ["new", "pin"])
        self.assertEqual(plan.prune, ())

    def test_latest_n_floor_kept_with_zero_counts(self) -> None:
        items = [
            art("a", BASE),
            art("b", BASE - timedelta(days=10)),
            art("c", BASE - timedelta(days=20)),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), ["a", "b"])
        self.assertEqual(names(plan.prune), ["c"])
        self.assertEqual(names(plan.protected), ["a", "b"])

    def test_latest_n_larger_than_input_keeps_all(self) -> None:
        items = [art("a", BASE)]
        plan = plan_retention(items, RetentionPolicy(min_latest=5))
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(plan.prune, ())

    def test_pinned_names_not_in_input_are_ignored(self) -> None:
        items = [art("a", BASE)]
        plan = plan_retention(items, RetentionPolicy(), pinned=["ghost"])
        self.assertEqual(names(plan.keep), [])
        self.assertEqual(names(plan.prune), ["a"])

    def test_pinned_and_protected_never_marked_for_deletion(self) -> None:
        items = [art(f"a{i}", BASE - timedelta(hours=i), size=i + 1) for i in range(12)]
        pinned = ["a3", "a9"]
        plan = plan_retention(items, RetentionPolicy(min_latest=2), pinned=pinned)
        pruned = set(names(plan.prune))
        self.assertNotIn("a3", pruned)
        self.assertNotIn("a9", pruned)
        self.assertNotIn("a0", pruned)
        self.assertNotIn("a1", pruned)
        self.assertEqual(set(names(plan.keep)) | pruned, set(names(items)))
        self.assertTrue(set(names(plan.keep)).isdisjoint(pruned))

    def test_pinned_accepts_any_iterable(self) -> None:
        items = [art("a", BASE), art("b", BASE - timedelta(days=9))]
        plan = plan_retention(items, RetentionPolicy(), pinned=(n for n in ["b"]))
        self.assertEqual(names(plan.keep), ["b"])


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_only_pruned(self) -> None:
        items = [
            art("a", BASE, size=100),
            art("b", BASE - timedelta(days=1), size=250),
            art("c", BASE - timedelta(days=2), size=1000),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1))
        self.assertEqual(names(plan.prune), ["b", "c"])
        self.assertEqual(plan.reclaimed_bytes, 1250)

    def test_pinned_bytes_are_not_reclaimed(self) -> None:
        items = [
            art("a", BASE, size=100),
            art("pin", BASE - timedelta(days=30), size=5000),
        ]
        plan = plan_retention(items, RetentionPolicy(), pinned=["pin"])
        self.assertEqual(plan.reclaimed_bytes, 100)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        items = [art("a", BASE, size=42)]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_default_size_is_zero(self) -> None:
        items = [Artifact("a", BASE), Artifact("b", BASE - timedelta(days=5))]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_is_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention([art("a", BASE, size=-1)], RetentionPolicy())

    def test_non_integer_size_is_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention([art("a", BASE, size=1.5)], RetentionPolicy())  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        for kwargs in (
            {"hourly": -1},
            {"daily": -1},
            {"weekly": -1},
            {"monthly": -1},
            {"min_latest": -1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(RetentionError):
                    plan_retention([], RetentionPolicy(**kwargs))

    def test_non_integer_counts_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention([], RetentionPolicy(daily=1.0))  # type: ignore[arg-type]
        with self.assertRaises(RetentionError):
            plan_retention([], RetentionPolicy(daily=True))  # type: ignore[arg-type]

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())

    def test_retention_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(RetentionError, ValueError))


if __name__ == "__main__":
    unittest.main()
