import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_091 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, *args, size=100, pinned=False, tz=UTC):
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts):
    return [a.name for a in artifacts]


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 3, 1, 10, 5),
            art("b", 2026, 3, 1, 10, 50),
            art("c", 2026, 3, 1, 11, 0),
            art("d", 2026, 3, 1, 9, 59),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("late", 2026, 3, 1, 23, 59, 59),
            art("midnight", 2026, 3, 2, 0, 0, 0),
            art("early", 2026, 3, 1, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight", "late"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-03-01 is a Sunday and 2026-03-02 a Monday: different ISO weeks.
        artifacts = [
            art("mon", 2026, 3, 2, 0, 0),
            art("sun", 2026, 3, 1, 23, 0),
            art("sat", 2026, 2, 28, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb-end", 2026, 2, 28, 23, 59),
            art("mar-start", 2026, 3, 1, 0, 0),
            art("feb-start", 2026, 2, 1, 0, 0),
            art("jan", 2026, 1, 15, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar-start", "feb-end"])
        self.assertEqual(names(plan.prune), ["feb-start", "jan"])

    def test_periods_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(200)
        ]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b199"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b198"], ("hourly",))
        self.assertEqual(plan.reasons["b195"], ("daily",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertEqual(set(names(plan.keep)), set(plan.reasons))

    def test_counts_beyond_available_buckets_keep_everything(self) -> None:
        artifacts = [art("x", 2026, 1, 1), art("y", 2026, 2, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=12, keep_latest=0))
        self.assertEqual(names(plan.keep), ["y", "x"])
        self.assertEqual(plan.prune, ())

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"n{h}", 2026, 3, 1, h) for h in range(10)]
        policy = RetentionPolicy(hourly=3, keep_latest=1)
        self.assertEqual(
            plan_retention(artifacts, policy), plan_retention(reversed(artifacts), policy)
        )


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-03-02 01:30 at +02:00 is 2026-03-01 23:30 UTC.
            art("offset", 2026, 3, 2, 1, 30, tz=plus_two),
            art("utc", 2026, 3, 1, 12, 0),
            art("next", 2026, 3, 2, 0, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["next", "offset"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_naive_timestamps_are_rejected(self) -> None:
        naive = Artifact("naive", datetime(2026, 3, 1), 1)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"n{d}", 2026, 3, d + 1) for d in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["n4", "n3"])
        self.assertEqual(plan.reasons["n4"], ("latest",))

    def test_pinned_survive_zero_counts_and_zero_floor(self) -> None:
        artifacts = [
            art("old-pinned", 2025, 1, 1, pinned=True),
            art("new", 2026, 1, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(names(plan.prune), ["new"])
        self.assertEqual(plan.protected_names, frozenset({"old-pinned"}))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("hour-winner", 2026, 3, 1, 10, 50),
            art("hour-loser", 2026, 3, 1, 10, 5, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["hour-winner", "hour-loser"])
        self.assertEqual(plan.reasons["hour-loser"], ("pinned",))

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=7 * i), i, pinned=i % 17 == 0)
            for i in range(150)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=5),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=3),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & {a.name for a in artifacts if a.pinned})
            self.assertFalse(pruned & plan.protected_names)

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [pinned], RetentionPolicy(keep_latest=0))

    def test_verify_plan_rejects_pruned_latest(self) -> None:
        newest = art("n", 2026, 1, 2)
        older = art("o", 2026, 1, 1)
        bad = RetentionPlan(keep=(older,), prune=(newest,))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [newest, older], RetentionPolicy(keep_latest=1))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 3, 3, size=1_000),
            art("drop1", 2026, 3, 2, size=250),
            art("drop2", 2026, 3, 1, size=4_096),
            art("pin", 2026, 2, 1, size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 4_346)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", 2026, 1, 1, size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=5))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
