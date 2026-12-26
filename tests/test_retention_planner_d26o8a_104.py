import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_104 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("naive", datetime(2026, 3, 1, 12, 0))

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("late-utc", at(2026, 3, 1, 23, 0)),
            # 2026-03-02 01:30 +05:00 is 2026-03-01 20:30 UTC: same UTC day.
            art("local-next-day", at(2026, 3, 2, 1, 30, tz=plus_five)),
            art("previous-day", at(2026, 2, 28, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late-utc", "previous-day"])
        self.assertEqual(names(plan.prune), ["local-next-day"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("utc-noon", at(2026, 3, 1, 12, 0)),
            # 05:00 -08:00 is 13:00 UTC, so this one is newer.
            art("pacific", at(2026, 3, 1, 5, 0, tz=minus_eight)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["pacific"])


class TestBucketBoundaries(unittest.TestCase):
    def assert_split(self, older: datetime, newer: datetime, policy: RetentionPolicy) -> None:
        artifacts = [art("older", older), art("newer", newer), art("newest", newer + timedelta(seconds=1))]
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep), ["newest", "older"])
        self.assertEqual(names(plan.prune), ["newer"])

    def test_hour_boundary(self) -> None:
        self.assert_split(at(2026, 3, 1, 10, 59, 59), at(2026, 3, 1, 11, 0), RetentionPolicy(hourly=2, keep_latest=0))

    def test_day_boundary(self) -> None:
        self.assert_split(at(2026, 3, 1, 23, 59, 59), at(2026, 3, 2, 0, 0), RetentionPolicy(daily=2, keep_latest=0))

    def test_iso_week_boundary(self) -> None:
        # 2026-03-01 is a Sunday; 2026-03-02 starts a new ISO week.
        self.assert_split(at(2026, 3, 1, 23, 59, 59), at(2026, 3, 2, 0, 0), RetentionPolicy(weekly=2, keep_latest=0))

    def test_month_boundary(self) -> None:
        self.assert_split(at(2026, 1, 31, 23, 59, 59), at(2026, 2, 1, 0, 0), RetentionPolicy(monthly=2, keep_latest=0))

    def test_same_week_across_days_shares_bucket(self) -> None:
        artifacts = [art("mon", at(2026, 3, 2, 9)), art("sun", at(2026, 3, 8, 9)), art("prev-sun", at(2026, 3, 1, 9))]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["sun", "prev-sun"])
        self.assertEqual(names(plan.prune), ["mon"])


class TestCombinedPolicy(unittest.TestCase):
    def test_hourly_and_daily_counts(self) -> None:
        start = at(2026, 3, 1, 0, 0)
        artifacts = [art(f"b{i:02d}", start + timedelta(hours=i)) for i in range(72)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=4, daily=3, keep_latest=0))
        # Newest four hours, plus the newest artifact of each of the last three days.
        self.assertEqual(names(plan.keep), ["b71", "b70", "b69", "b68", "b47", "b23"])
        self.assertEqual(plan.reasons["b71"], ("hourly", "daily"))
        self.assertEqual(plan.reasons["b47"], ("daily",))
        self.assertEqual(len(plan.prune), 66)

    def test_monthly_keeps_newest_per_month(self) -> None:
        artifacts = [
            art("jan-early", at(2026, 1, 3)),
            art("jan-late", at(2026, 1, 28)),
            art("feb", at(2026, 2, 14)),
            art("mar", at(2026, 3, 9)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb", "jan-late"])
        self.assertEqual(names(plan.prune), ["jan-early"])

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 3, 1, i)) for i in range(10)]
        policy = RetentionPolicy(hourly=3, keep_latest=1)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(reversed(artifacts), policy))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            art("neg", at(2026, 3, 1), size=-1)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", at(2026, 3, 1)), art("dup", at(2026, 3, 2))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art("a", at(2026, 3, 1, 1), size=10),
            art("b", at(2026, 3, 1, 2), size=20, pinned=True),
            art("c", at(2026, 3, 1, 3), size=30),
            art("d", at(2026, 3, 1, 4), size=40),
            art("e", at(2026, 3, 1, 5), size=50),
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["e", "d", "b"])
        self.assertEqual(names(plan.prune), ["c", "a"])
        self.assertEqual(plan.reasons, {"e": ("latest",), "d": ("latest",), "b": ("pinned",)})

    def test_pinned_kept_without_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])

    def test_pinned_overrides_bucket_rules(self) -> None:
        artifacts = [art("old-pinned", at(2026, 3, 1, 10, 5), pinned=True), art("new", at(2026, 3, 1, 10, 50))]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old-pinned"])
        self.assertEqual(plan.prune, ())

    def test_floor_larger_than_inventory_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_reclaimed_bytes(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(plan.reclaimed_bytes, 30 + 10)
        self.assertEqual(plan.to_dict()["reclaimed_bytes"], 40)

    def test_reclaimed_bytes_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_never_prunes_protected_across_policies(self) -> None:
        for hourly in range(3):
            for keep_latest in range(4):
                plan = plan_retention(self.artifacts, RetentionPolicy(hourly=hourly, keep_latest=keep_latest))
                pruned = set(names(plan.prune))
                newest = set(["e", "d", "c"][:keep_latest])
                self.assertNotIn("b", pruned)
                self.assertFalse(pruned & newest)
                self.assertEqual(len(plan.keep) + len(plan.prune), len(self.artifacts))

    def test_verify_rejects_pruned_pinned(self) -> None:
        pinned = self.artifacts[1]
        tampered = RetentionPlan(keep=tuple(a for a in self.artifacts if a is not pinned), prune=(pinned,))
        with self.assertRaisesRegex(RetentionSafetyError, "pinned"):
            verify_plan(tampered, RetentionPolicy(keep_latest=0))

    def test_verify_rejects_pruned_latest(self) -> None:
        newest = self.artifacts[-1]
        tampered = RetentionPlan(keep=tuple(self.artifacts[:-1]), prune=(newest,))
        with self.assertRaisesRegex(RetentionSafetyError, "protected"):
            verify_plan(tampered, RetentionPolicy(keep_latest=1))
