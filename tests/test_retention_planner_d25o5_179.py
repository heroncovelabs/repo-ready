import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_179 import (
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

    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        # 23:30 at UTC-5 on March 1 is 04:30 UTC on March 2: same day as "early".
        eastern = timezone(timedelta(hours=-5))
        artifacts = [
            art("early", at(2026, 3, 2, 1, 0)),
            art("late-local", at(2026, 3, 1, 23, 30, tz=eastern)),
            art("prev-day", at(2026, 3, 1, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late-local", "prev-day"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_keep_and_prune_are_ordered_newest_first(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 3, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(names(plan.prune), ["a2", "a1", "a0"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            art("h10-end", at(2026, 3, 1, 10, 59, 59)),
            art("h11-start", at(2026, 3, 1, 11, 0, 0)),
            art("h11-end", at(2026, 3, 1, 11, 59, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-end", "h10-end"])
        self.assertEqual(names(plan.prune), ["h11-start"])

    def test_day_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("d1-end", at(2026, 3, 1, 23, 59, 59)),
            art("d2-start", at(2026, 3, 2, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2-start"])

    def test_iso_week_starts_on_monday(self) -> None:
        # 2026-03-01 is a Sunday, 2026-03-02 a Monday.
        artifacts = [
            art("mon-early", at(2026, 2, 23, 9)),
            art("sun-late", at(2026, 3, 1, 23, 59)),
            art("mon-next", at(2026, 3, 2, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon-next", "sun-late"])
        self.assertEqual(names(plan.prune), ["mon-early"])

    def test_iso_week_spanning_year_end_is_one_bucket(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [
            art("dec31", at(2026, 12, 31, 12)),
            art("jan01", at(2027, 1, 1, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan01"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jan-start", at(2026, 1, 1, 0, 0)),
            art("jan-end", at(2026, 1, 31, 23, 59, 59)),
            art("feb-start", at(2026, 2, 1, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb-start", "jan-end"])
        self.assertEqual(names(plan.prune), ["jan-start"])

    def test_combined_gfs_schedule(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [art(f"b{i:03d}", start + timedelta(hours=6 * i)) for i in range(240)]
        policy = RetentionPolicy(hourly=3, daily=7, weekly=4, monthly=3, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        newest = names(tuple(sorted(artifacts, key=lambda a: a.created_at, reverse=True)))
        self.assertEqual(plan.reasons[newest[0]], ("latest", "hourly", "daily", "weekly", "monthly"))
        hourly = [n for n, r in plan.reasons.items() if "hourly" in r]
        daily = [n for n, r in plan.reasons.items() if "daily" in r]
        weekly = [n for n, r in plan.reasons.items() if "weekly" in r]
        monthly = [n for n, r in plan.reasons.items() if "monthly" in r]
        self.assertEqual((len(hourly), len(daily), len(weekly), len(monthly)), (3, 7, 4, 3))
        self.assertEqual(len(plan.keep) + len(plan.prune), 240)
        self.assertLess(len(plan.keep), 20)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 3, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_policy_keeps_newest_artifact(self) -> None:
        artifacts = [art("old", at(2026, 3, 1)), art("new", at(2026, 3, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_pinned_artifact_kept_when_all_counts_are_zero(self) -> None:
        artifacts = [
            art("release", at(2025, 6, 1), pinned=True),
            art("a", at(2026, 3, 1)),
            art("b", at(2026, 3, 2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertIn("release", plan.protected)

    def test_pinned_overrides_bucket_pruning(self) -> None:
        # Both share an hour; hourly=1 would prune "older" without the pin.
        artifacts = [
            art("older", at(2026, 3, 1, 10, 5), pinned=True),
            art("newer", at(2026, 3, 1, 10, 55)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "older"])
        self.assertEqual(plan.prune, ())

    def test_floor_larger_than_inventory_keeps_everything(self) -> None:
        artifacts = [art("a", at(2026, 3, 1)), art("b", at(2026, 3, 2))]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("release", at(2026, 3, 1), pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = art("latest", at(2026, 3, 1))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"})))

    def test_verify_plan_rejects_artifact_both_kept_and_pruned(self) -> None:
        item = art("x", at(2026, 3, 1))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(item,), prune=(item,)))

    def test_no_protected_artifact_pruned_across_policies(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            art(f"b{i:03d}", start + timedelta(hours=5 * i), pinned=i % 17 == 0) for i in range(150)
        ]
        for keep_latest in (0, 1, 3):
            for count in (0, 1, 4):
                policy = RetentionPolicy(count, count, count, count, keep_latest)
                plan = plan_retention(artifacts, policy)
                pruned = set(names(plan.prune))
                self.assertFalse(pruned & plan.protected)
                self.assertFalse(any(a.pinned for a in plan.prune))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [
            art("a", at(2026, 3, 1, 1), size=1_000),
            art("b", at(2026, 3, 1, 2), size=2_500, pinned=True),
            art("c", at(2026, 3, 1, 3), size=4_000),
            art("d", at(2026, 3, 1, 4), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c", "a"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)
        self.assertEqual(plan.retained_bytes, 10_500)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("bad", at(2026, 3, 1), size=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", at(2026, 3, 1)), art("x", at(2026, 3, 2))], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
