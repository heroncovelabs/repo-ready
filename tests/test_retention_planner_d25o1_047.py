import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_047 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        naive = Artifact("a", datetime(2024, 1, 1, 12), 1)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())

    def test_buckets_use_utc_not_local_offset(self) -> None:
        # 00:30 at +05:00 is 19:30 UTC on Jan 1, the same UTC day as "b".
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("a", 2024, 1, 2, 0, 30, tz=plus_five),
            art("b", 2024, 1, 1, 20, 0),
            art("c", 2023, 12, 31, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b", "c"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_ordering_across_offsets_is_by_instant(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [art("utc", 2024, 1, 1, 12), art("west", 2024, 1, 1, 5, tz=minus_eight)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["west"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h11-late", 2024, 3, 1, 11, 59, 59),
            art("h11-early", 2024, 3, 1, 11, 0, 0),
            art("h10-late", 2024, 3, 1, 10, 59, 59),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-late", "h10-late"])
        self.assertEqual(plan.reasons["h10-late"], ("hourly",))

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d2", 2024, 3, 2, 0, 0, 0),
            art("d1-late", 2024, 3, 1, 23, 59, 59),
            art("d1-early", 2024, 3, 1, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2", "d1-late"])

    def test_weekly_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            art("mon", 2024, 1, 8, 0, 0),
            art("sun", 2024, 1, 7, 23, 59),
            art("sat", 2024, 1, 6, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])

    def test_weekly_uses_iso_year_across_new_year(self) -> None:
        # Monday 2024-12-30 starts ISO week 1 of 2025.
        artifacts = [
            art("jan1", 2025, 1, 1, 9, 0),
            art("dec30", 2024, 12, 30, 9, 0),
            art("dec29", 2024, 12, 29, 9, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1", "dec29"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb1", 2024, 2, 1, 0, 0),
            art("jan31", 2024, 1, 31, 23, 59),
            art("jan1", 2024, 1, 1, 0, 0),
            art("dec", 2023, 12, 15, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb1", "jan31"])

    def test_combined_schedule_records_every_reason(self) -> None:
        start = datetime(2024, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"build-{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(4 * 90)
        ]
        policy = RetentionPolicy(hourly=4, daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        newest = names(plan.keep)[0]
        self.assertEqual(newest, "build-359")
        self.assertEqual(plan.reasons[newest], ("hourly", "daily", "weekly", "monthly"))
        counts = {label: 0 for label in ("hourly", "daily", "weekly", "monthly")}
        for why in plan.reasons.values():
            for label in why:
                counts[label] += 1
        self.assertEqual(counts, {"hourly": 4, "daily": 7, "weekly": 4, "monthly": 3})
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestSafetyFloor(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [art(f"b{day}", 2024, 5, day, 12) for day in range(1, 6)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b5", "b4"])
        self.assertEqual(plan.reasons["b5"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b5"])

    def test_floor_larger_than_inventory_keeps_all(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_invalid_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=True)


class TestPinned(unittest.TestCase):
    def test_pinned_kept_with_zero_counts_and_no_floor(self) -> None:
        artifacts = [
            art("new", 2024, 6, 2, 0),
            art("release", 2023, 1, 1, 0, pinned=True),
            art("old", 2022, 1, 1, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(names(plan.prune), ["new", "old"])
        self.assertEqual(plan.reasons["release"], ("pinned",))

    def test_pinned_outside_schedule_overrides_prune(self) -> None:
        artifacts = [
            art("m6", 2024, 6, 1, 0),
            art("m5", 2024, 5, 1, 0),
            art("m4-pinned", 2024, 4, 1, 0, pinned=True),
            art("m3", 2024, 3, 1, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["m6", "m4-pinned"])
        self.assertIn("m4-pinned", plan.protected)

    def test_pinned_does_not_consume_bucket_slot_elsewhere(self) -> None:
        artifacts = [
            art("d2", 2024, 6, 2, 12),
            art("d1-pinned", 2024, 6, 1, 18, pinned=True),
            art("d1", 2024, 6, 1, 6),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(plan.reasons["d1-pinned"], ("pinned", "daily"))
        self.assertEqual(names(plan.prune), ["d1"])

    def test_no_pinned_or_protected_artifact_is_pruned(self) -> None:
        start = datetime(2024, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"a{i}", start + timedelta(hours=5 * i), i, pinned=i % 7 == 0)
            for i in range(200)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, weekly=2, keep_latest=4))
        pruned = set(names(plan.prune))
        self.assertTrue(pruned)
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))

    def test_verify_plan_rejects_tampered_plan(self) -> None:
        pinned = art("p", 2024, 1, 1, pinned=True)
        floor = art("f", 2024, 1, 2)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2024, 7, 3, size=1_000),
            art("gone-1", 2024, 7, 2, size=250),
            art("pin", 2024, 7, 1, size=9_999, pinned=True),
            art("gone-2", 2024, 6, 30, size=4_096),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["gone-1", "gone-2"])
        self.assertEqual(plan.reclaimed_bytes, 250 + 4_096)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_invalid_artifacts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2024, 1, 1, size=-1)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2024, 1, 1), art("a", 2024, 1, 2)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
