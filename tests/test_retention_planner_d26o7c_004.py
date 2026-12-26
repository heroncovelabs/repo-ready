import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_004 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *when: int, size: int = 100, pinned: bool = False, tz=UTC) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 1, 1, 12), 10)

    def test_offset_timestamp_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifact = art("a", 2026, 1, 1, 1, 30, tz=plus_two)
        self.assertEqual(artifact.created_at, datetime(2025, 12, 31, 23, 30, tzinfo=UTC))
        self.assertIs(artifact.created_at.tzinfo, UTC)

    def test_buckets_use_utc_not_local_day(self) -> None:
        # Both are 2026-01-01 local in +02:00 but fall on different UTC days.
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            art("late", 2026, 1, 1, 12, tz=plus_two),
            art("early", 2026, 1, 1, 1, tz=plus_two),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "early"])

    def test_negative_size_and_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", 2026, 1, 1, size=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10-59", 2026, 3, 1, 10, 59, 59),
            art("h10-00", 2026, 3, 1, 10, 0, 0),
            art("h11-00", 2026, 3, 1, 11, 0, 0),
            art("h09-30", 2026, 3, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-00", "h10-59"])
        self.assertEqual(names(plan.prune), ["h10-00", "h09-30"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", 2026, 3, 1, 23, 59, 59),
            art("after", 2026, 3, 2, 0, 0, 0),
            art("same-day", 2026, 3, 1, 8),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["same-day"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-03-01 is a Sunday; 2026-03-02 starts a new ISO week.
        artifacts = [
            art("mon", 2026, 3, 2, 0, 0),
            art("sun", 2026, 3, 1, 23, 0),
            art("sat", 2026, 2, 28, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spanning_year_end_is_one_bucket(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [art("jan1", 2027, 1, 1), art("dec31", 2026, 12, 31)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("apr", 2026, 4, 1, 0, 0),
            art("mar-end", 2026, 3, 31, 23, 59),
            art("mar-start", 2026, 3, 1),
            art("feb", 2026, 2, 14),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["apr", "mar-end"])
        self.assertEqual(names(plan.prune), ["mar-start", "feb"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(4 * 90)
        ]
        policy = RetentionPolicy(hourly=3, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        newest = artifacts[-1].name
        self.assertEqual(plan.reasons[newest], ("hourly", "daily", "weekly", "monthly"))
        for tier, count in (("hourly", 3), ("daily", 7), ("weekly", 4), ("monthly", 3)):
            tagged = [n for n, why in plan.reasons.items() if tier in why]
            self.assertEqual(len(tagged), count, tier)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"d{d}", 2026, 5, d) for d in range(1, 11)]
        policy = RetentionPolicy(daily=4)
        self.assertEqual(
            plan_retention(artifacts, policy), plan_retention(reversed(artifacts), policy)
        )


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"d{d}", 2026, 5, d) for d in range(1, 6)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["d5", "d4"])
        self.assertEqual(plan.reasons["d5"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention([art("old", 2026, 1, 1), art("new", 2026, 1, 2)], RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("release", 2025, 1, 1, pinned=True),
            art("old", 2025, 6, 1),
            art("new", 2026, 1, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [art("newer", 2026, 3, 1, 12), art("older", 2026, 3, 1, 6, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "older"])
        self.assertEqual(plan.prune, ())

    def test_pinned_does_not_consume_floor(self) -> None:
        artifacts = [art("a", 2026, 1, 1, pinned=True), art("b", 2026, 1, 2), art("c", 2026, 1, 3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["c", "a"])

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i}", start + timedelta(hours=7 * i), 1, pinned=i % 11 == 0)
            for i in range(200)
        ]
        newest = {a.name for a in artifacts[-3:]}
        for policy in (
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1, keep_latest=3),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = {a.name for a in plan.prune}
            self.assertFalse(pruned & newest)
            self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pin(self) -> None:
        pinned = art("pinned", 2026, 1, 1, pinned=True)
        newest = art("newest", 2026, 1, 2)
        bad = RetentionPlan(keep=(newest,), prune=(pinned,))
        with self.assertRaisesRegex(ValueError, "pinned"):
            verify_plan(bad, [pinned, newest], RetentionPolicy(keep_latest=0))

    def test_verify_plan_rejects_pruned_floor(self) -> None:
        older, newest = art("older", 2026, 1, 1), art("newest", 2026, 1, 2)
        bad = RetentionPlan(keep=(older,), prune=(newest,))
        with self.assertRaisesRegex(ValueError, "newest"):
            verify_plan(bad, [older, newest], RetentionPolicy(keep_latest=1))

    def test_verify_plan_rejects_non_partition(self) -> None:
        a, b = art("a", 2026, 1, 1), art("b", 2026, 1, 2)
        with self.assertRaisesRegex(ValueError, "partition"):
            verify_plan(RetentionPlan(keep=(b,), prune=()), [a, b], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("d3", 2026, 5, 3, size=300),
            art("d2", 2026, 5, 2, size=2_000),
            art("d1", 2026, 5, 1, size=50_000, pinned=True),
            art("d0", 2026, 4, 30, size=7),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["d2", "d0"])
        self.assertEqual(plan.reclaimed_bytes, 2_007)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", 2026, 1, 1, size=999)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
