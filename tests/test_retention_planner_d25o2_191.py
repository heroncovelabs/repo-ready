import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_191 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


class TestArtifactValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 1, 1))

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("   ", BASE)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", BASE, size=-1)

    def test_non_int_size_rejected(self) -> None:
        with self.assertRaises(TypeError):
            art("a", BASE, size=1.5)

    def test_policy_rejects_negative_and_non_int(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(TypeError):
            RetentionPolicy(weekly=True)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())

    def test_non_artifact_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["a"], RetentionPolicy())

    def test_non_policy_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([], {"daily": 1})


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("h10a", datetime(2024, 3, 10, 10, 5, tzinfo=UTC)),
            art("h10b", datetime(2024, 3, 10, 10, 50, tzinfo=UTC)),
            art("h09", datetime(2024, 3, 10, 9, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2))
        self.assertEqual(plan.keep, ("h10b", "h09"))
        self.assertEqual(plan.prune, ("h10a",))
        self.assertEqual(plan.reasons["h10b"], ("hourly",))

    def test_daily_boundary_at_utc_midnight(self) -> None:
        arts = [
            art("day10", datetime(2024, 3, 10, 0, 0, tzinfo=UTC)),
            art("day09late", datetime(2024, 3, 9, 23, 59, 59, tzinfo=UTC)),
            art("day09early", datetime(2024, 3, 9, 0, 0, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(plan.keep, ("day10", "day09late"))
        self.assertEqual(plan.prune, ("day09early",))

    def test_timezone_aware_offsets_compared_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2024-03-10 01:30 at UTC+2 is 2024-03-09 23:30 UTC: a different day.
        arts = [
            art("ten", datetime(2024, 3, 10, 8, 0, tzinfo=UTC)),
            art("nine-local", datetime(2024, 3, 10, 1, 30, tzinfo=plus_two)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(plan.keep, ("ten", "nine-local"))

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2024-03-03 (Sunday) belongs to ISO week 9; 2024-03-04 (Monday) to week 10.
        arts = [
            art("wk10", datetime(2024, 3, 4, 0, 0, tzinfo=UTC)),
            art("wk09", datetime(2024, 3, 3, 23, 0, tzinfo=UTC)),
            art("wk09early", datetime(2024, 2, 27, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=1))
        self.assertEqual(plan.keep, ("wk10",))
        plan = plan_retention(arts, RetentionPolicy(weekly=2))
        self.assertEqual(plan.keep, ("wk10", "wk09"))
        self.assertEqual(plan.prune, ("wk09early",))

    def test_monthly_boundary_at_month_end(self) -> None:
        arts = [
            art("mar", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb-end", datetime(2024, 2, 29, 23, 59, tzinfo=UTC)),
            art("feb-start", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(plan.keep, ("mar", "feb-end"))
        self.assertEqual(plan.prune, ("feb-start",))

    def test_zero_counts_keep_nothing_without_latest(self) -> None:
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ("a", "b"))
        self.assertEqual(plan.reasons, {"a": (), "b": ()})

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3, latest=2))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.kept_bytes, 0)


class TestLatestAndPins(unittest.TestCase):
    def test_latest_floor_kept_even_with_zero_counts(self) -> None:
        arts = [art(f"n{i}", BASE - timedelta(hours=i)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(latest=2))
        self.assertEqual(plan.keep, ("n0", "n1"))
        self.assertEqual(plan.reasons["n0"], ("latest",))
        self.assertEqual(plan.prune, ("n2", "n3"))

    def test_latest_larger_than_population(self) -> None:
        plan = plan_retention([art("only", BASE)], RetentionPolicy(latest=5))
        self.assertEqual(plan.keep, ("only",))
        self.assertEqual(plan.prune, ())

    def test_pinned_artifact_always_kept(self) -> None:
        arts = [
            art("old-pinned", BASE - timedelta(days=400), pinned=True),
            art("new", BASE),
        ]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.keep, ("old-pinned",))
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(plan.prune, ("new",))

    def test_pinned_does_not_consume_bucket_slot(self) -> None:
        arts = [
            art("pin", datetime(2024, 3, 10, 11, 0, tzinfo=UTC), pinned=True),
            art("free", datetime(2024, 3, 10, 10, 0, tzinfo=UTC)),
            art("older", datetime(2024, 3, 10, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2))
        self.assertEqual(plan.keep, ("pin", "free", "older"))
        self.assertEqual(plan.reasons["pin"], ("pinned",))

    def test_pinned_plus_latest_reason_listed_together(self) -> None:
        arts = [art("pin", BASE, pinned=True)]
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest=1))
        self.assertEqual(plan.reasons["pin"], ("pinned", "latest"))

class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_and_kept_bytes(self) -> None:
        arts = [
            art("new", BASE, size=100),
            art("mid", BASE - timedelta(days=1), size=200),
            art("old", BASE - timedelta(days=2), size=400),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("new",))
        self.assertEqual(plan.prune, ("mid", "old"))
        self.assertEqual(plan.kept_bytes, 100)
        self.assertEqual(plan.reclaimed_bytes, 600)

    def test_pinned_bytes_not_reclaimed(self) -> None:
        arts = [
            art("pinned", BASE - timedelta(days=30), size=500, pinned=True),
            art("old", BASE - timedelta(days=31), size=70),
        ]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 70)
        self.assertEqual(plan.kept_bytes, 500)

    def test_pruned_and_kept_never_overlap(self) -> None:
        arts = [art(f"a{i}", BASE - timedelta(hours=i * 7), size=i + 1) for i in range(30)]
        plan = plan_retention(
            arts, RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, latest=2)
        )
        self.assertFalse(set(plan.keep) & set(plan.prune))
        self.assertEqual(set(plan.keep) | set(plan.prune), {a.name for a in arts})
        self.assertEqual(plan.kept_bytes + plan.reclaimed_bytes, sum(a.size_bytes for a in arts))

    def test_protected_artifacts_never_pruned(self) -> None:
        arts = [
            art("pin", BASE - timedelta(days=900), size=1, pinned=True),
            art("latest", BASE, size=2),
            art("drop", BASE - timedelta(days=5), size=4),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest=1))
        self.assertNotIn("pin", plan.prune)
        self.assertNotIn("latest", plan.prune)
        self.assertEqual(plan.prune, ("drop",))
        self.assertEqual(plan.reclaimed_bytes, 4)


if __name__ == "__main__":
    unittest.main()
