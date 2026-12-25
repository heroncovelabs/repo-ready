import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_397 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False):
    return Artifact(name, created_at, size, pinned)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", datetime(2026, 1, 1, 12), 1)

    def test_negative_size_and_counts_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("a", at(2026, 1, 1), -1)
        with self.assertRaises(RetentionError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(RetentionError):
            RetentionPolicy(keep_latest=True)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("a", at(2026, 1, 2))]
        with self.assertRaises(RetentionError):
            plan_retention(artifacts, RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-03-02 01:30+02:00 is 2026-03-01 23:30 UTC: same UTC day as "b".
        artifacts = [
            art("a", at(2026, 3, 2, 1, 30, tz=plus_two)),
            art("b", at(2026, 3, 1, 22, 0)),
            art("c", at(2026, 2, 28, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a", "c"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 10:00-05:00 is 15:00 UTC, newer than 12:00 UTC despite the wall clock.
        artifacts = [
            art("utc", at(2026, 3, 1, 12)),
            art("est", at(2026, 3, 1, 10, tz=minus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["est"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-late", at(2026, 5, 1, 10, 59, 59)),
            art("h10-early", at(2026, 5, 1, 10, 0, 0)),
            art("h09", at(2026, 5, 1, 9, 59, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h10-late", "h09"])
        self.assertEqual(names(plan.prune), ["h10-early"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("midnight", at(2026, 5, 2, 0, 0, 0)),
            art("before", at(2026, 5, 1, 23, 59, 59)),
            art("morning", at(2026, 5, 1, 8, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight", "before"])
        self.assertEqual(plan.reasons["before"], ("daily",))

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("mon", at(2026, 1, 5, 0, 0)),
            art("sun", at(2026, 1, 4, 23, 59)),
            art("thu", at(2026, 1, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["thu"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("mar", at(2026, 3, 1, 0, 0)),
            art("feb-end", at(2026, 2, 28, 23, 59)),
            art("feb-start", at(2026, 2, 1, 0, 0)),
            art("jan", at(2026, 1, 31, 23, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb-end"])
        self.assertEqual(names(plan.prune), ["feb-start", "jan"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = at(2026, 4, 30, 23)
        artifacts = [
            art(f"b{i:03d}", start - timedelta(hours=i)) for i in range(24 * 60)
        ]
        policy = RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=2)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(
            plan.reasons["b000"], ("latest", "hourly", "daily", "weekly", "monthly")
        )
        self.assertEqual(plan.reasons["b002"], ("hourly",))
        # Newest of 2026-04-29 and 2026-04-28 are their 23:00 builds.
        self.assertEqual(plan.reasons["b024"], ("daily",))
        self.assertEqual(plan.reasons["b048"], ("daily",))
        # 2026-04-26 is the Sunday ending the previous ISO week.
        self.assertEqual(plan.reasons["b096"], ("weekly",))
        # 2026-03-31 23:00 is the newest March build.
        self.assertEqual(plan.reasons["b720"], ("monthly",))
        self.assertEqual(len(plan.keep), 7)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor_and_pins(self) -> None:
        artifacts = [
            art("new", at(2026, 6, 3)),
            art("mid", at(2026, 6, 2)),
            art("old", at(2026, 6, 1), pinned=True),
            art("oldest", at(2026, 5, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["new", "mid", "old"])
        self.assertEqual(names(plan.prune), ["oldest"])
        self.assertEqual(plan.protected, frozenset({"new", "mid"}))
        self.assertEqual(plan.reasons["old"], ("pinned",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("a", at(2026, 6, 1)), art("b", at(2026, 6, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b"])

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("late", at(2026, 6, 1, 18)),
            art("early", at(2026, 6, 1, 6), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "early"])
        self.assertEqual(plan.prune, ())

    def test_floor_larger_than_input_keeps_everything(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 6, 1, i)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", at(2026, 6, 1), pinned=True)
        plan = RetentionPlan(
            keep=(), prune=(pinned,), reasons={}, protected=frozenset()
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("l", at(2026, 6, 1))
        plan = RetentionPlan(
            keep=(), prune=(latest,), reasons={}, protected=frozenset({"l"})
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)

    def test_verify_plan_rejects_overlap(self) -> None:
        a = art("a", at(2026, 6, 1))
        plan = RetentionPlan(keep=(a,), prune=(a,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_only_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 7, 3), size=1_000),
            art("pin", at(2026, 7, 2), size=5_000, pinned=True),
            art("drop1", at(2026, 7, 1), size=250),
            art("drop2", at(2026, 6, 30), size=750),
            art("empty", at(2026, 6, 29), size=0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2", "empty"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_no_artifacts(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=5, keep_latest=3))
        self.assertEqual((plan.keep, plan.prune), ((), ()))
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
