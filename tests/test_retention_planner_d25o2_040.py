import random
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_040 import Artifact, RetentionPolicy, plan_retention

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_bucket(self) -> None:
        base = datetime(2026, 5, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            art("h12a", base + timedelta(minutes=5)),
            art("h12b", base + timedelta(minutes=40)),
            art("h11", base - timedelta(minutes=30)),
            art("h10", base - timedelta(minutes=90)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h12b", "h11"])
        self.assertEqual(names(plan.prune), ["h12a", "h10"])
        self.assertEqual(plan.reasons["h11"], ("hourly",))

    def test_daily_weekly_monthly_counts(self) -> None:
        start = datetime(2026, 1, 1, 6, 0, tzinfo=UTC)
        artifacts = [art(f"d{i:03d}", start + timedelta(days=i)) for i in range(90)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0))
        kept = names(plan.keep)
        # Newest is 2026-03-31 (Tuesday): days 89, 88, 87; week fills with 89 and Sunday 2026-03-29 (day 87);
        # months fill with Mar 31, Feb 28 (day 58) and Jan 31 (day 30).
        self.assertEqual(kept, ["d089", "d088", "d087", "d058", "d030"])
        self.assertEqual(plan.reasons["d089"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d087"], ("daily", "weekly"))
        self.assertEqual(len(plan.prune), 85)

    def test_input_order_does_not_matter(self) -> None:
        start = datetime(2026, 2, 1, tzinfo=UTC)
        artifacts = [art(f"a{i:02d}", start + timedelta(hours=7 * i)) for i in range(40)]
        policy = RetentionPolicy(hourly=4, daily=3, weekly=2, monthly=1)
        expected = plan_retention(artifacts, policy)
        shuffled = artifacts[:]
        random.Random(7).shuffle(shuffled)
        self.assertEqual(plan_retention(shuffled, policy), expected)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=5))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc_buckets(self) -> None:
        plus2 = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-03-01 00:30 +02:00 is 2026-02-28 22:30 UTC, so it belongs to February.
            art("feb_late", datetime(2026, 3, 1, 0, 30, tzinfo=plus2)),
            art("feb_early", datetime(2026, 2, 10, 9, 0, tzinfo=UTC)),
            art("mar", datetime(2026, 3, 1, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb_late"])
        self.assertEqual(names(plan.prune), ["feb_early"])

    def test_ordering_uses_absolute_instant(self) -> None:
        minus5 = timezone(timedelta(hours=-5))
        artifacts = [
            art("utc_noon", datetime(2026, 6, 1, 12, 0, tzinfo=UTC)),
            art("ny_eight", datetime(2026, 6, 1, 8, 0, tzinfo=minus5)),  # 13:00 UTC, newer
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["ny_eight"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 1, 1))], RetentionPolicy())


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            art("before", datetime(2026, 4, 1, 10, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 4, 1, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_day_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("late", datetime(2026, 4, 1, 23, 59, 59, tzinfo=UTC)),
            art("midnight", datetime(2026, 4, 2, 0, 0, 0, tzinfo=UTC)),
            art("next", datetime(2026, 4, 2, 0, 0, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["next", "late"])
        self.assertEqual(names(plan.prune), ["midnight"])

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            art("sun", datetime(2026, 5, 3, 23, 0, tzinfo=UTC)),  # Sunday
            art("mon", datetime(2026, 5, 4, 1, 0, tzinfo=UTC)),  # Monday, new ISO week
            art("sat", datetime(2026, 5, 2, 12, 0, tzinfo=UTC)),  # same week as Sunday
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spans_new_year(self) -> None:
        artifacts = [
            art("dec29", datetime(2025, 12, 29, 12, 0, tzinfo=UTC)),  # ISO 2026-W01
            art("jan2", datetime(2026, 1, 2, 12, 0, tzinfo=UTC)),  # ISO 2026-W01
        ]
        weekly = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(weekly.keep), ["jan2"])
        monthly = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(monthly.keep), ["jan2", "dec29"])


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 7, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i), pinned=(i == 0)) for i in range(6)]

    def test_zero_counts_still_keep_pinned_and_latest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b5", "b4", "b0"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b5", "b0"])

    def test_pinned_overrides_gfs_pruning(self) -> None:
        artifacts = [
            art("new", datetime(2026, 8, 1, 10, 30, tzinfo=UTC)),
            art("same_hour_pinned", datetime(2026, 8, 1, 10, 5, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "same_hour_pinned"])
        self.assertEqual(plan.prune, ())

    def test_protected_never_pruned(self) -> None:
        rng = random.Random(42)
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"x{i}", start + timedelta(minutes=rng.randrange(200_000)), pinned=rng.random() < 0.2)
            for i in range(200)
        ]
        policy = RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=5)
        plan = plan_retention(artifacts, policy)
        newest_first = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
        latest = set(names(tuple(newest_first[:5])))
        for artifact in plan.prune:
            self.assertFalse(artifact.pinned)
            self.assertNotIn(artifact.name, latest)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_invalid_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", ts), art("dup", ts + timedelta(hours=1))], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        start = datetime(2026, 9, 1, tzinfo=UTC)
        artifacts = [
            art("keep_latest", start + timedelta(days=3), size=1_000),
            art("pinned_big", start + timedelta(days=2), size=5_000_000, pinned=True),
            art("old1", start + timedelta(days=1), size=250),
            art("old0", start, size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["old1", "old0"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        start = datetime(2026, 9, 1, tzinfo=UTC)
        artifacts = [art(f"k{i}", start + timedelta(days=i), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("neg", datetime(2026, 1, 1, tzinfo=UTC), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
