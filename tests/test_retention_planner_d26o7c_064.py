import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_064 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", utc(2026, 5, 1, 10, 5)),
            art("b", utc(2026, 5, 1, 10, 50)),
            art("c", utc(2026, 5, 1, 11, 10)),
            art("d", utc(2026, 5, 1, 9, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_granularities_combine_and_record_reasons(self) -> None:
        start = utc(2026, 1, 1)
        artifacts = [art(f"d{i:03d}", start + timedelta(days=i)) for i in range(120)]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # Newest is 2026-04-30 (Thursday, ISO week 18).
        self.assertEqual(
            names(plan.keep),
            ["d119", "d118", "d117", "d115", "d089", "d058"],
        )
        self.assertEqual(plan.reasons["d119"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d115"], ("weekly",))
        self.assertEqual(plan.reasons["d089"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 120)

    def test_counts_larger_than_history_keep_everything(self) -> None:
        artifacts = [art("a", utc(2026, 5, 1)), art("b", utc(2026, 5, 2))]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b", "a"])
        self.assertEqual(plan.prune, ())

    def test_ties_are_ordered_by_name(self) -> None:
        moment = utc(2026, 5, 1, 12)
        artifacts = [art("z", moment), art("a", moment)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(names(plan.prune), ["z"])


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        artifacts = [
            art("before", utc(2026, 5, 1, 23, 59, 59)),
            art("after", utc(2026, 5, 2, 0, 0, 0)),
            art("older", utc(2026, 5, 1, 8)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["older"])

    def test_hour_boundary(self) -> None:
        artifacts = [
            art("late", utc(2026, 5, 1, 10, 59, 59)),
            art("on_the_hour", utc(2026, 5, 1, 11, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["on_the_hour", "late"])

    def test_iso_week_starts_on_monday(self) -> None:
        # 2026-05-03 is a Sunday, 2026-05-04 a Monday.
        artifacts = [
            art("sat", utc(2026, 5, 2, 12)),
            art("sun", utc(2026, 5, 3, 23, 59)),
            art("mon", utc(2026, 5, 4, 0, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spanning_new_year(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [
            art("dec31", utc(2026, 12, 31, 12)),
            art("jan1", utc(2027, 1, 1, 12)),
            art("dec27", utc(2026, 12, 27, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1", "dec27"])
        self.assertEqual(names(plan.prune), ["dec31"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jan31", utc(2026, 1, 31, 23, 59)),
            art("feb1", utc(2026, 2, 1, 0, 0)),
            art("jan15", utc(2026, 1, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb1", "jan31"])
        self.assertEqual(names(plan.prune), ["jan15"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("morning", utc(2026, 2, 28, 10)),
            # Local date is March 1st, but this is 2026-02-28T20:30Z.
            art("evening", datetime(2026, 3, 1, 1, 30, tzinfo=plus_five)),
            art("prev_day", utc(2026, 2, 27, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["evening", "prev_day"])
        self.assertEqual(names(plan.prune), ["morning"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("utc_noon", utc(2026, 6, 1, 12)),
            # 05:00-08:00 is 13:00Z, so it is the newer artifact.
            art("pacific", datetime(2026, 6, 1, 5, tzinfo=minus_eight)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["pacific"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 5, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = utc(2026, 3, 1)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i)) for i in range(6)]

    def test_pinned_kept_with_zero_counts(self) -> None:
        self.artifacts[0] = art("b0", self.artifacts[0].created_at, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b0"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertIn("b0", plan.protected)

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("new", utc(2026, 5, 1, 18)),
            art("old_pinned", utc(2026, 5, 1, 6), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old_pinned"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_kept_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b5", "b4"])
        self.assertEqual(plan.reasons["b4"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b5"])

    def test_no_protected_artifact_is_pruned(self) -> None:
        self.artifacts[1] = art("b1", self.artifacts[1].created_at, pinned=True)
        policy = RetentionPolicy(daily=1, weekly=1, keep_latest=2)
        plan = plan_retention(self.artifacts, policy)
        pruned = set(names(plan.prune))
        self.assertTrue(plan.protected)
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", utc(2026, 5, 1), pinned=True)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        floor = art("f", utc(2026, 5, 1))
        bad = RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"}))
        with self.assertRaises(RuntimeError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        artifacts = [
            art("keep", utc(2026, 5, 3), size=1_000),
            art("drop1", utc(2026, 5, 2), size=250),
            art("pin", utc(2026, 5, 1), size=4_096, pinned=True),
            art("drop2", utc(2026, 4, 30), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", utc(2026, 5, 1), size=500)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", utc(2026, 5, 1), size=-1)], RetentionPolicy())

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("a", utc(2026, 5, 1)), art("a", utc(2026, 5, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
