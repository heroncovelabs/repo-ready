import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_b10 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
PLUS_TWO = timezone(timedelta(hours=2))


def art(name, ts, size=1, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


class TestArtifactValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, 0, 0), 1)

    def test_non_datetime_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", "2026-01-01T00:00:00Z", 1)  # type: ignore[arg-type]

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("", datetime(2026, 1, 1, tzinfo=UTC), 1)

    def test_non_string_name_rejected(self):
        with self.assertRaises(ValueError):
            Artifact(None, datetime(2026, 1, 1, tzinfo=UTC), 1)  # type: ignore[arg-type]

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, tzinfo=UTC), -1)

    def test_bool_and_float_size_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, tzinfo=UTC), True)
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, tzinfo=UTC), 1.5)  # type: ignore[arg-type]


class TestPolicyValidation(unittest.TestCase):
    def test_defaults_are_zero(self):
        p = RetentionPolicy()
        self.assertEqual((p.hourly, p.daily, p.weekly, p.monthly, p.min_latest), (0, 0, 0, 0, 0))

    def test_negative_count_rejected(self):
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            with self.subTest(field=field_name):
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{field_name: -1})

    def test_non_int_count_rejected(self):
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetentionPolicy(weekly=True)  # type: ignore[arg-type]


class TestPlanInputValidation(unittest.TestCase):
    def test_duplicate_names_rejected(self):
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", ts), art("a", ts)], RetentionPolicy())

    def test_non_artifact_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention(["not-an-artifact"], RetentionPolicy())  # type: ignore[list-item]

    def test_non_policy_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([], {"daily": 1})  # type: ignore[arg-type]

    def test_empty_input_gives_empty_plan(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan, RetentionPlan(keep=(), prune=()))
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestGfsClassification(unittest.TestCase):
    def setUp(self):
        # Hourly artifacts for 3 consecutive hours, two in the same hour.
        self.base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        self.artifacts = [
            art("h0", self.base),
            art("h0-late", self.base + timedelta(minutes=59)),
            art("h1", self.base + timedelta(hours=1)),
            art("h2", self.base + timedelta(hours=2)),
        ]

    def test_hourly_keeps_newest_per_hour(self):
        plan = plan_retention(self.artifacts, RetentionPolicy(hourly=2))
        # Newest per hour for the last two hours: h2 and the newest in 13:00 (h1).
        self.assertEqual(names(plan.keep), {"h2", "h1"})
        self.assertEqual(names(plan.prune), {"h0", "h0-late"})

    def test_hourly_bucket_boundary_is_exact_hour(self):
        # 12:59:59 belongs to hour 12, 13:00:00 belongs to hour 13.
        arts = [
            art("end12", datetime(2026, 3, 10, 12, 59, 59, tzinfo=UTC)),
            art("start13", datetime(2026, 3, 10, 13, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2))
        self.assertEqual(names(plan.keep), {"end12", "start13"})

    def test_daily_keeps_newest_per_day(self):
        arts = [
            art("d1a", datetime(2026, 3, 1, 8, tzinfo=UTC)),
            art("d1b", datetime(2026, 3, 1, 20, tzinfo=UTC)),
            art("d2", datetime(2026, 3, 2, 9, tzinfo=UTC)),
            art("d3", datetime(2026, 3, 3, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), {"d2", "d3"})
        self.assertEqual(names(plan.prune), {"d1a", "d1b"})

    def test_daily_midnight_boundary(self):
        arts = [
            art("before", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 3, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_weekly_uses_iso_weeks(self):
        # 2026-01-04 is a Sunday (ISO week 1 of 2026 ends 2026-01-04).
        # 2026-01-05 is Monday of ISO week 2.
        arts = [
            art("sun_w1", datetime(2026, 1, 4, 23, tzinfo=UTC)),
            art("mon_w2", datetime(2026, 1, 5, 1, tzinfo=UTC)),
            art("wed_w2", datetime(2026, 1, 7, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2))
        self.assertEqual(names(plan.keep), {"wed_w2", "sun_w1"})
        self.assertEqual(names(plan.prune), {"mon_w2"})

    def test_weekly_iso_year_boundary(self):
        # 2027-01-01 is a Friday and belongs to ISO week 53 of 2026.
        arts = [
            art("dec28", datetime(2026, 12, 28, 12, tzinfo=UTC)),
            art("jan1", datetime(2027, 1, 1, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1))
        self.assertEqual(names(plan.keep), {"jan1"})
        self.assertEqual(names(plan.prune), {"dec28"})

    def test_monthly_keeps_newest_per_month(self):
        arts = [
            art("jan", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb-late", datetime(2026, 2, 28, 22, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), {"feb-late", "jan"})
        self.assertEqual(names(plan.prune), {"feb"})

    def test_year_boundary_for_monthly(self):
        arts = [
            art("dec", datetime(2025, 12, 31, 23, tzinfo=UTC)),
            art("jan", datetime(2026, 1, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), {"dec", "jan"})

    def test_counts_are_distinct_buckets_not_artifacts(self):
        # Many artifacts within one day should not consume the daily budget.
        arts = [art(f"x{i}", datetime(2026, 5, 1, i, tzinfo=UTC)) for i in range(10)]
        arts.append(art("older", datetime(2026, 4, 30, 5, tzinfo=UTC)))
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), {"x9", "older"})

    def test_gfs_rules_combine(self):
        arts = [
            art("new", datetime(2026, 6, 15, 10, tzinfo=UTC)),
            art("same-day-old", datetime(2026, 6, 15, 1, tzinfo=UTC)),
            art("last-month", datetime(2026, 5, 20, 10, tzinfo=UTC)),
            art("last-year", datetime(2025, 6, 1, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(
            arts, RetentionPolicy(daily=1, monthly=2)
        )
        self.assertEqual(names(plan.keep), {"new", "last-month"})
        self.assertEqual(names(plan.prune), {"same-day-old", "last-year"})

    def test_keep_and_prune_sorted_newest_first(self):
        plan = plan_retention(self.artifacts, RetentionPolicy(hourly=1))
        all_ts = [a.created_at for a in plan.keep + plan.prune]
        self.assertEqual(all_ts, sorted(all_ts, reverse=True))

    def test_same_timestamp_tie_is_deterministic(self):
        ts = datetime(2026, 3, 10, 12, tzinfo=UTC)
        arts = [art("b", ts), art("a", ts)]
        plan = plan_retention(arts, RetentionPolicy(hourly=1))
        self.assertEqual(names(plan.keep), {"b"})
        self.assertEqual([a.name for a in plan.keep], ["b"])
        self.assertEqual([a.name for a in plan.prune], ["a"])


class TestTimezones(unittest.TestCase):
    def test_non_utc_offset_is_bucketed_in_utc(self):
        # 2026-03-10 01:30 at +02:00 is 2026-03-09 23:30 UTC.
        local = art("local", datetime(2026, 3, 10, 1, 30, tzinfo=PLUS_TWO))
        other = art("utc-day", datetime(2026, 3, 10, 0, 10, tzinfo=UTC))
        plan = plan_retention([local, other], RetentionPolicy(daily=2))
        # Both are kept because they fall on different UTC days.
        self.assertEqual(names(plan.keep), {"local", "utc-day"})

    def test_same_utc_day_across_offsets_counts_once(self):
        # 2026-03-10 09:00 at +02:00 == 07:00 UTC, same day as 23:00 UTC on the 10th.
        a = art("plus2", datetime(2026, 3, 10, 9, tzinfo=PLUS_TWO))
        b = art("utc", datetime(2026, 3, 10, 23, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), {"utc"})
        self.assertEqual(names(plan.prune), {"plus2"})

    def test_returned_artifacts_are_originals(self):
        a = art("a", datetime(2026, 3, 10, 9, tzinfo=PLUS_TWO))
        plan = plan_retention([a], RetentionPolicy(daily=1))
        self.assertIs(plan.keep[0], a)


class TestPinnedAndFloor(unittest.TestCase):
    def setUp(self):
        self.ts = datetime(2026, 7, 1, tzinfo=UTC)

    def test_pinned_kept_even_with_zero_counts(self):
        arts = [
            art("old-pinned", self.ts - timedelta(days=400), pinned=True),
            art("old", self.ts - timedelta(days=401)),
        ]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(names(plan.prune), {"old"})

    def test_pinned_is_never_pruned_with_any_policy(self):
        arts = [
            art(f"p{i}", self.ts - timedelta(days=i), pinned=(i % 2 == 0))
            for i in range(20)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1),
            RetentionPolicy(min_latest=0, daily=1),
        ):
            with self.subTest(policy=policy):
                plan = plan_retention(arts, policy)
                for a in plan.prune:
                    self.assertFalse(a.pinned)
                self.assertTrue(
                    {a.name for a in arts if a.pinned} <= names(plan.keep)
                )

    def test_min_latest_floor_with_zero_counts(self):
        arts = [art(f"a{i}", self.ts - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"a0", "a1"})
        self.assertEqual(names(plan.prune), {"a2", "a3", "a4"})

    def test_min_latest_larger_than_input_keeps_all(self):
        arts = [art("a", self.ts), art("b", self.ts - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(names(plan.keep), {"a", "b"})
        self.assertEqual(plan.prune, ())

    def test_min_latest_zero_and_counts_zero_prunes_everything_unpinned(self):
        arts = [art("a", self.ts), art("b", self.ts - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_min_latest_uses_utc_ordering_not_input_order(self):
        newest = art("newest", datetime(2026, 7, 1, 12, tzinfo=UTC))
        older_local = art("older-local", datetime(2026, 7, 1, 13, tzinfo=PLUS_TWO))  # 11:00Z
        oldest = art("oldest", datetime(2026, 6, 1, tzinfo=UTC))
        plan = plan_retention([oldest, older_local, newest], RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), {"newest", "older-local"})
        self.assertEqual(names(plan.prune), {"oldest"})

    def test_pinned_and_floor_combine_with_gfs(self):
        arts = [
            art("pin", self.ts - timedelta(days=100), pinned=True),
            art("recent", self.ts),
            art("mid", self.ts - timedelta(days=10)),
            art("drop", self.ts - timedelta(days=11)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1, daily=0))
        self.assertEqual(names(plan.keep), {"pin", "recent"})
        self.assertEqual(names(plan.prune), {"mid", "drop"})


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_is_sum_of_pruned_sizes(self):
        ts = datetime(2026, 7, 1, tzinfo=UTC)
        arts = [
            art("a", ts, size=100),
            art("b", ts - timedelta(days=1), size=250),
            art("c", ts - timedelta(days=2), size=1000, pinned=True),
            art("d", ts - timedelta(days=3), size=5000),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.prune), {"b", "d"})
        self.assertEqual(plan.reclaimed_bytes, 5250)

    def test_reclaimed_zero_when_nothing_pruned(self):
        ts = datetime(2026, 7, 1, tzinfo=UTC)
        plan = plan_retention([art("a", ts, size=999)], RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_zero_size_artifacts_reclaim_nothing(self):
        ts = datetime(2026, 7, 1, tzinfo=UTC)
        arts = [art("a", ts, size=0), art("b", ts - timedelta(days=1), size=0)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_keep_plus_prune_partition_input(self):
        ts = datetime(2026, 7, 1, tzinfo=UTC)
        arts = [art(f"a{i}", ts - timedelta(hours=i * 7), size=i + 1) for i in range(30)]
        plan = plan_retention(arts, RetentionPolicy(hourly=3, daily=2, weekly=1, min_latest=1))
        self.assertEqual(names(plan.keep) | names(plan.prune), names(arts))
        self.assertEqual(names(plan.keep) & names(plan.prune), set())
        self.assertEqual(
            plan.reclaimed_bytes, sum(a.size_bytes for a in plan.prune)
        )


if __name__ == "__main__":
    unittest.main()
