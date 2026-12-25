import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_079 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTierClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", at(2026, 3, 1, 10, 5)),
            art("h10b", at(2026, 3, 1, 10, 55)),
            art("h11", at(2026, 3, 1, 11, 0)),
            art("h09", at(2026, 3, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11", "h10b"})
        self.assertEqual(names(plan.prune), {"h10a", "h09"})
        self.assertEqual(plan.reasons["h10b"], ("hourly",))

    def test_combined_tiers_record_every_reason(self) -> None:
        start = at(2026, 1, 1, 12)
        artifacts = [art(f"d{i:02d}", start + timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # d59 is 2026-03-01 (Sunday, ISO week 9); d58 is 2026-02-28, newest in February;
        # d52 is 2026-02-22, the Sunday closing ISO week 8.
        self.assertEqual(plan.reasons["d59"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d58"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["d57"], ("daily",))
        self.assertEqual(plan.reasons["d52"], ("weekly",))
        self.assertEqual(names(plan.keep), {"d59", "d58", "d57", "d52"})
        self.assertEqual(len(plan.prune), 56)

    def test_zero_counts_with_no_floor_prunes_everything_unpinned(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("b", at(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), {"a", "b"})

    def test_result_is_independent_of_input_order(self) -> None:
        artifacts = [art(f"x{i}", at(2026, 5, 1) + timedelta(hours=7 * i)) for i in range(20)]
        policy = RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


class TestBucketBoundaries(unittest.TestCase):
    def test_day_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", at(2026, 4, 1, 23, 59, 59)),
            art("after", at(2026, 4, 2, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "after"})

    def test_hour_boundary_is_exclusive(self) -> None:
        artifacts = [
            art("end", at(2026, 4, 1, 10, 59, 59, 999999)),
            art("start", at(2026, 4, 1, 11, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"start"})
        self.assertEqual(names(plan.prune), {"end"})

    def test_week_boundary_uses_iso_weeks(self) -> None:
        # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 is Monday of week 2.
        artifacts = [
            art("sun", at(2026, 1, 4, 18)),
            art("sat", at(2026, 1, 3, 18)),
            art("mon", at(2026, 1, 5, 6)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_iso_week_spanning_new_year_is_one_bucket(self) -> None:
        # 2020-12-31 and 2021-01-01 both belong to ISO week 53 of 2020.
        artifacts = [art("dec31", at(2020, 12, 31, 12)), art("jan01", at(2021, 1, 1, 12))]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan01"})

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jan31", at(2026, 1, 31, 23, 59)),
            art("feb01", at(2026, 2, 1, 0, 0)),
            art("jan15", at(2026, 1, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb01", "jan31"})
        self.assertEqual(names(plan.prune), {"jan15"})


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-04-02 01:30 at +02:00 is 2026-04-01 23:30 UTC, the same UTC day as "utc".
        artifacts = [
            art("offset", at(2026, 4, 2, 1, 30, tz=plus_two)),
            art("utc", at(2026, 4, 1, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"offset"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_ordering_uses_instants_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("wall_late", at(2026, 4, 1, 12, 0)),
            art("wall_early", at(2026, 4, 1, 8, 0, tz=minus_five)),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"wall_early"})

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 1, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_pinned_artifacts_survive_zero_counts(self) -> None:
        artifacts = [
            art("old_pinned", at(2020, 1, 1), pinned=True),
            art("old", at(2020, 1, 2)),
            art("new", at(2026, 1, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old_pinned"})
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))

    def test_pinned_overrides_tier_pruning(self) -> None:
        artifacts = [
            art("a", at(2026, 6, 1, 10, 10), pinned=True),
            art("b", at(2026, 6, 1, 10, 20)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a", "b"})
        self.assertEqual(plan.reasons["b"], ("hourly",))
        self.assertEqual(plan.prune, ())

    def test_latest_floor_survives_zero_counts(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 2, 1) + timedelta(minutes=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b4", "b3"})
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_one_latest(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("b", at(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b"})

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        start = at(2025, 1, 1)
        artifacts = [
            art(f"r{i:03d}", start + timedelta(hours=13 * i), size=i, pinned=i % 17 == 0)
            for i in range(300)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=4, daily=7, weekly=4, monthly=6, keep_latest=2),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = names(plan.prune)
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(names(plan.keep) | pruned, names(artifacts))

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        bad = RetentionPlan(
            keep=(),
            prune=(art("p", at(2026, 1, 1), pinned=True),),
            reasons={},
            protected=frozenset(),
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        bad = RetentionPlan(
            keep=(),
            prune=(art("latest", at(2026, 1, 1)),),
            reasons={},
            protected=frozenset({"latest"}),
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 3, 3), size=1_000),
            art("p1", at(2026, 3, 2), size=250),
            art("p2", at(2026, 3, 1), size=4_096),
            art("pinned", at(2026, 2, 1), size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"p1", "p2"})
        self.assertEqual(plan.reclaimed_bytes, 4_346)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", at(2026, 1, 1), size=500)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=5))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", at(2026, 1, 1), size=-1)], RetentionPolicy())

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("dup", at(2026, 1, 1)), art("dup", at(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
