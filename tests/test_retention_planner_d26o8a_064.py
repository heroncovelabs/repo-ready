import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_064 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(year, month, day, hour=0, minute=0, tz=UTC):
    return datetime(year, month, day, hour, minute, tzinfo=tz)


def art(name, created_at, size=100, pinned=False):
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts):
    return [a.name for a in artifacts]


class TestTierClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", at(2026, 3, 1, 10, 5)),
            art("h10b", at(2026, 3, 1, 10, 50)),
            art("h11a", at(2026, 3, 1, 11, 10)),
            art("h11b", at(2026, 3, 1, 11, 40)),
            art("h09", at(2026, 3, 1, 9, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2))
        self.assertEqual(names(plan.keep), ["h11b", "h10b"])
        self.assertEqual(names(plan.prune), ["h11a", "h10a", "h09"])
        self.assertEqual(plan.reasons["h11b"], ("latest", "hourly"))
        self.assertEqual(plan.reasons["h10b"], ("hourly",))

    def test_daily_weekly_monthly_tiers(self) -> None:
        start = at(2026, 1, 1, 12)
        artifacts = [art(f"d{i:03d}", start + timedelta(days=i)) for i in range(90)]
        plan = plan_retention(
            artifacts, RetentionPolicy(daily=3, weekly=2, monthly=3)
        )
        kept = set(names(plan.keep))
        # Newest is 2026-03-31 (Tuesday). Daily: Mar 31, 30, 29.
        self.assertTrue({"d089", "d088", "d087"} <= kept)
        # Weekly: Mar 31 (ISO week 14) and Sunday Mar 29 (ISO week 13).
        self.assertEqual(plan.reasons["d087"], ("daily", "weekly"))
        # Monthly: Mar 31, Feb 28, Jan 31.
        self.assertEqual(plan.reasons["d058"], ("monthly",))
        self.assertEqual(plan.reasons["d030"], ("monthly",))
        self.assertEqual(len(kept), 5)
        self.assertEqual(len(plan.keep) + len(plan.prune), 90)

    def test_tier_with_fewer_buckets_than_count_keeps_all_buckets(self) -> None:
        artifacts = [art("a", at(2026, 5, 1)), art("b", at(2026, 5, 2))]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10))
        self.assertEqual(names(plan.keep), ["b", "a"])
        self.assertEqual(plan.prune, ())

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        artifacts = [
            art("before", at(2026, 6, 1, 23, 59)),
            art("after", at(2026, 6, 2, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_iso_week_starts_monday(self) -> None:
        artifacts = [
            art("sun", at(2026, 6, 7, 23, 59)),  # Sunday, ISO week 23
            art("mon", at(2026, 6, 8, 0, 0)),  # Monday, ISO week 24
            art("sat", at(2026, 6, 6, 12, 0)),  # Saturday, ISO week 23
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spans_year_end(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [
            art("dec31", at(2026, 12, 31, 8)),
            art("jan01", at(2027, 1, 1, 8)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=1))
        self.assertEqual(names(plan.keep), ["jan01"])
        self.assertEqual(names(plan.prune), ["dec31"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jan_end", at(2026, 1, 31, 23, 59)),
            art("feb_start", at(2026, 2, 1, 0, 0)),
            art("jan_mid", at(2026, 1, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), ["feb_start", "jan_end"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # 2026-06-02 03:00+05:00 is 2026-06-01 22:00 UTC: same UTC day as "utc".
        artifacts = [
            art("utc", at(2026, 6, 1, 10)),
            art("offset", at(2026, 6, 2, 3, tz=plus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), ["offset"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("utc_noon", at(2026, 6, 1, 12)),
            art("pst_morning", at(2026, 6, 1, 9, tz=minus_eight)),  # 17:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["pst_morning"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 6, 1))], RetentionPolicy())


class TestSafetyFloorAndPins(unittest.TestCase):
    def setUp(self) -> None:
        start = at(2026, 4, 1)
        self.artifacts = [
            art(f"b{i}", start + timedelta(hours=i), size=10 * (i + 1))
            for i in range(6)
        ]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b5", "b4"])
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_floor_is_one(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b5"])

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("old_pin", at(2020, 1, 1), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b5", "old_pin"])
        self.assertEqual(plan.reasons["old_pin"], ("pinned",))

    def test_pinned_artifact_outside_tiers_is_kept(self) -> None:
        artifacts = [
            art("new", at(2026, 4, 2, 10)),
            art("same_day_pin", at(2026, 4, 2, 1), pinned=True),
            art("same_day", at(2026, 4, 2, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), ["new", "same_day_pin"])
        self.assertEqual(names(plan.prune), ["same_day"])

    def test_invalid_policy_rejected(self) -> None:
        for kwargs in ({"keep_latest": 0}, {"daily": -1}, {"weekly": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetentionPolicy(**kwargs)

    def test_verify_plan_rejects_pruning_protected(self) -> None:
        pinned = art("pin", at(2026, 1, 1), pinned=True)
        newest = art("newest", at(2026, 2, 1))
        policy = RetentionPolicy()
        for victim in (pinned, newest):
            bad = RetentionPlan(keep=(), prune=(victim,))
            with self.subTest(victim=victim.name):
                with self.assertRaises(RetentionSafetyError):
                    verify_plan(bad, [pinned, newest], policy)

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            art(f"x{i}", start + timedelta(hours=7 * i), pinned=i % 11 == 0)
            for i in range(200)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=4),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(any(a.pinned for a in plan.prune))
            newest = sorted(artifacts, key=lambda a: a.created_at)[-policy.keep_latest :]
            self.assertTrue(pruned.isdisjoint(names(newest)))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 7, 3), size=1_000),
            art("pin", at(2026, 7, 1), size=5_000, pinned=True),
            art("drop1", at(2026, 7, 2), size=250),
            art("drop2", at(2026, 6, 30), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", at(2026, 7, 1), size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("bad", at(2026, 7, 1), size=-1)], RetentionPolicy())

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(
                [art("dup", at(2026, 7, 1)), art("dup", at(2026, 7, 2))],
                RetentionPolicy(),
            )


if __name__ == "__main__":
    unittest.main()
