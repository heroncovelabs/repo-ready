import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27n2_054 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def names(items: tuple[Artifact, ...]) -> list[str]:
    return [item.name for item in items]


class TestValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_rejects_negative_size_and_counts(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_rejects_duplicate_names(self) -> None:
        when = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", when), art("a", when + timedelta(hours=1))], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_offset_timestamps_bucket_by_utc_instant(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # 2026-03-02 02:00+05:00 is 2026-03-01 21:00 UTC, same UTC day as "b".
        a = art("a", datetime(2026, 3, 2, 2, tzinfo=plus_five))
        b = art("b", datetime(2026, 3, 1, 20, tzinfo=UTC))
        plan = plan_retention([a, b], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_ordering_uses_utc_instant(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        # 2026-03-01 20:00-08:00 is 2026-03-02 04:00 UTC, newer than "b".
        a = art("a", datetime(2026, 3, 1, 20, tzinfo=minus_eight))
        b = art("b", datetime(2026, 3, 2, 1, tzinfo=UTC))
        plan = plan_retention([b, a], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["a"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-59", datetime(2026, 5, 1, 10, 59, 59, tzinfo=UTC)),
            art("h11-00", datetime(2026, 5, 1, 11, 0, 0, tzinfo=UTC)),
            art("h11-30", datetime(2026, 5, 1, 11, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-30", "h10-59"])
        self.assertEqual(names(plan.prune), ["h11-00"])

    def test_daily_keeps_newest_per_day_up_to_count(self) -> None:
        start = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [
            art(f"d{day}-{hour}", start + timedelta(days=day, hours=hour))
            for day in range(4)
            for hour in (1, 23)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d3-23", "d2-23", "d1-23"])
        self.assertEqual(len(plan.prune), 5)

    def test_weekly_uses_iso_weeks(self) -> None:
        artifacts = [
            art("sun", datetime(2026, 5, 3, 23, 59, tzinfo=UTC)),  # ISO week 18
            art("mon", datetime(2026, 5, 4, 0, 0, tzinfo=UTC)),  # ISO week 19
            art("tue", datetime(2026, 5, 5, 0, 0, tzinfo=UTC)),  # ISO week 19
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tue", "sun"])
        self.assertEqual(names(plan.prune), ["mon"])

    def test_monthly_boundary_across_year(self) -> None:
        artifacts = [
            art("nov", datetime(2025, 11, 15, tzinfo=UTC)),
            art("dec-end", datetime(2025, 12, 31, 23, 59, 59, tzinfo=UTC)),
            art("dec-mid", datetime(2025, 12, 15, tzinfo=UTC)),
            art("jan", datetime(2026, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan", "dec-end"])
        self.assertEqual(names(plan.prune), ["dec-mid", "nov"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", start + timedelta(days=i)) for i in range(60)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=3, keep_latest=1)
        )
        # a59 is 2026-03-01, a58 is 2026-02-28 (newest of February).
        self.assertEqual(plan.reasons["a59"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a58"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["a57"], ("daily",))
        # a30 is 2026-01-31, the newest artifact of January.
        self.assertEqual(plan.reasons["a30"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 2, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(hours=i)) for i in range(6)]

    def test_safety_floor_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b5", "b4"])
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_pinned_kept_even_with_zero_counts_and_floor(self) -> None:
        artifacts = self.artifacts + [art("old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old"])
        self.assertEqual(plan.reasons["old"], ("pinned",))
        self.assertEqual(len(plan.prune), 6)

    def test_pinned_overrides_bucket_loser(self) -> None:
        same_day = datetime(2026, 2, 1, 12, tzinfo=UTC)
        artifacts = [
            art("newest", same_day + timedelta(hours=2)),
            art("pinned", same_day, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newest", "pinned"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_deleting_protected(self) -> None:
        pinned = art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        latest = art("l", datetime(2026, 1, 2, tzinfo=UTC))
        policy = RetentionPolicy(keep_latest=1)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan((latest,), (pinned,), {"l": ("latest",)}), [pinned, latest], policy)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan((pinned,), (latest,), {"p": ("pinned",)}), [pinned, latest], policy)

    def test_never_prunes_protected_across_policies(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"c{i}", start + timedelta(hours=7 * i), pinned=i % 5 == 0) for i in range(50)
        ]
        for counts in [(0, 0, 0, 0), (3, 2, 1, 1), (24, 7, 4, 12)]:
            for floor in (0, 1, 3):
                policy = RetentionPolicy(*counts, keep_latest=floor)
                plan = plan_retention(artifacts, policy)
                pruned = set(names(plan.prune))
                self.assertFalse(any(a.pinned for a in plan.prune))
                self.assertFalse({f"c{49 - i}" for i in range(floor)} & pruned)


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        start = datetime(2026, 4, 1, tzinfo=UTC)
        artifacts = [
            art("keep", start + timedelta(days=3), size=1_000),
            art("p1", start + timedelta(days=2), size=250),
            art("pin", start + timedelta(days=1), size=4_096, pinned=True),
            art("p2", start, size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["p1", "p2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        when = datetime(2026, 4, 1, tzinfo=UTC)
        plan = plan_retention([art("only", when, size=10)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan_retention([], RetentionPolicy()).reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
