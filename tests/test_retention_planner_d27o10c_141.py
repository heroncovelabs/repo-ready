import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_141 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name=name, timestamp=when, size=size, pinned=pinned)


class TestPolicyValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_non_integer_count_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetentionPolicy(weekly=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RetentionPolicy(latest=True)  # type: ignore[arg-type]

    def test_non_policy_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([], policy={"daily": 1})  # type: ignore[arg-type]


class TestArtifactValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2024, 1, 1), 1)

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("  ", BASE, 1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", BASE, -1)

    def test_non_integer_size_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Artifact("a", BASE, 1.0)  # type: ignore[arg-type]

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)])

    def test_mapping_input_accepted(self) -> None:
        plan = plan_retention(
            [{"name": "a", "timestamp": BASE, "size": 5}],
            RetentionPolicy(latest=1),
        )
        self.assertEqual(plan.keep, ("a",))

    def test_mapping_missing_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([{"name": "a", "size": 5}])

    def test_non_artifact_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["a"])

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(42)  # type: ignore[arg-type]


class TestEmptyAndFloor(unittest.TestCase):
    def test_empty_input_gives_empty_plan(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_zero_counts_prune_everything_unpinned(self) -> None:
        arts = [art("a", BASE, 100), art("b", BASE - timedelta(days=1), 200)]
        plan = plan_retention(arts)
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ("a", "b"))
        self.assertEqual(plan.reclaimed_bytes, 300)

    def test_latest_floor_kept_even_with_zero_counts(self) -> None:
        arts = [
            art("old", BASE - timedelta(days=30), 10),
            art("mid", BASE - timedelta(days=2), 20),
            art("new", BASE, 30),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest=2))
        self.assertEqual(plan.keep, ("new", "mid"))
        self.assertEqual(plan.prune, ("old",))
        self.assertEqual(plan.reasons["new"], ("latest",))
        self.assertEqual(plan.reclaimed_bytes, 10)

    def test_latest_larger_than_input_keeps_all(self) -> None:
        arts = [art("a", BASE, 1)]
        plan = plan_retention(arts, RetentionPolicy(latest=10))
        self.assertEqual(plan.keep, ("a",))
        self.assertEqual(plan.prune, ())


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("h10a", datetime(2024, 3, 15, 10, 5, tzinfo=UTC), 1),
            art("h10b", datetime(2024, 3, 15, 10, 50, tzinfo=UTC), 2),
            art("h09", datetime(2024, 3, 15, 9, 30, tzinfo=UTC), 4),
            art("h08", datetime(2024, 3, 15, 8, 0, tzinfo=UTC), 8),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2))
        self.assertEqual(plan.keep, ("h10b", "h09"))
        self.assertEqual(plan.prune, ("h10a", "h08"))
        self.assertEqual(plan.reclaimed_bytes, 9)
        self.assertEqual(plan.kept_bytes, 6)

    def test_daily_boundary_at_utc_midnight(self) -> None:
        arts = [
            art("d15", datetime(2024, 3, 15, 0, 0, tzinfo=UTC)),
            art("d14late", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(plan.keep, ("d15", "d14late"))
        self.assertEqual(plan.prune, ())

    def test_daily_limit_one_keeps_only_newest_day(self) -> None:
        arts = [
            art("a", datetime(2024, 3, 15, 1, tzinfo=UTC)),
            art("b", datetime(2024, 3, 14, 23, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("a",))
        self.assertEqual(plan.prune, ("b",))

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        # 2024-03-10 is a Sunday (ISO week 10); 2024-03-11 is Monday (week 11).
        arts = [
            art("sun", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2))
        self.assertEqual(plan.keep, ("mon", "sun"))
        plan = plan_retention(arts, RetentionPolicy(weekly=1))
        self.assertEqual(plan.keep, ("mon",))
        self.assertEqual(plan.prune, ("sun",))

    def test_monthly_boundary_and_year_rollover(self) -> None:
        arts = [
            art("jan31", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb01", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("dec31", datetime(2023, 12, 31, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(plan.keep, ("feb01", "jan31"))
        self.assertEqual(plan.prune, ("dec31",))

    def test_timezone_aware_non_utc_converted_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2024-03-15 01:30 at +02:00 is 2024-03-14 23:30 UTC -> previous UTC day.
        local = datetime(2024, 3, 15, 1, 30, tzinfo=plus_two)
        arts = [
            art("local", local),
            art("utc15", datetime(2024, 3, 15, 0, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(plan.keep, ("utc15", "local"))
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("utc15",))

    def test_combined_rules_record_all_reasons(self) -> None:
        arts = [
            art("new", datetime(2024, 3, 15, 12, tzinfo=UTC)),
            art("old", datetime(2024, 3, 1, 12, tzinfo=UTC)),
        ]
        policy = RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, latest=1)
        plan = plan_retention(arts, policy)
        self.assertEqual(plan.reasons["new"], ("daily", "hourly", "latest", "monthly", "weekly"))
        self.assertEqual(plan.prune, ("old",))

    def test_ties_on_timestamp_broken_by_name(self) -> None:
        when = datetime(2024, 3, 15, 12, tzinfo=UTC)
        plan = plan_retention([art("b", when), art("a", when)], RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("b",))
        self.assertEqual(plan.prune, ("a",))


class TestPinnedAndBytes(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        arts = [
            art("pin", BASE - timedelta(days=400), 50, pinned=True),
            art("gone", BASE - timedelta(days=400), 70),
        ]
        plan = plan_retention(arts)
        self.assertEqual(plan.keep, ("pin",))
        self.assertEqual(plan.prune, ("gone",))
        self.assertEqual(plan.reasons["pin"], ("pinned",))
        self.assertEqual(plan.reclaimed_bytes, 70)

    def test_pinned_is_never_pruned_under_any_policy(self) -> None:
        arts = [art(f"p{i}", BASE - timedelta(hours=i), 1, pinned=(i % 2 == 0)) for i in range(20)]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1))
        pinned_names = {a.name for a in arts if a.pinned}
        self.assertTrue(pinned_names.issubset(set(plan.keep)))
        self.assertTrue(pinned_names.isdisjoint(set(plan.prune)))

    def test_pinned_older_artifact_does_not_block_bucket_selection(self) -> None:
        arts = [
            art("pinned_old", datetime(2024, 3, 1, 12, tzinfo=UTC), 5, pinned=True),
            art("day15", datetime(2024, 3, 15, 12, tzinfo=UTC), 7),
            art("day15early", datetime(2024, 3, 15, 1, tzinfo=UTC), 9),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("day15", "pinned_old"))
        self.assertEqual(plan.prune, ("day15early",))
        self.assertEqual(plan.reasons["day15"], ("daily",))
        self.assertEqual(plan.reasons["pinned_old"], ("pinned",))
        self.assertEqual(plan.reclaimed_bytes, 9)

    def test_reclaimed_bytes_and_partition_are_exact(self) -> None:
        arts = [
            art("a", datetime(2024, 3, 15, 12, tzinfo=UTC), 100),
            art("b", datetime(2024, 3, 14, 12, tzinfo=UTC), 200),
            art("c", datetime(2024, 3, 13, 12, tzinfo=UTC), 400, pinned=True),
            art("d", datetime(2024, 3, 12, 12, tzinfo=UTC), 800),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(plan.keep, ("a", "b", "c"))
        self.assertEqual(plan.prune, ("d",))
        self.assertEqual(plan.reclaimed_bytes, 800)
        self.assertEqual(plan.kept_bytes, 700)
        self.assertEqual(set(plan.keep) & set(plan.prune), set())

    def test_kept_and_reclaimed_bytes_sum_to_total(self) -> None:
        arts = [
            art("a", datetime(2024, 3, 15, 12, tzinfo=UTC), 11),
            art("b", datetime(2024, 3, 14, 12, tzinfo=UTC), 22, pinned=True),
            art("c", datetime(2024, 3, 13, 12, tzinfo=UTC), 33),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(plan.keep, ("a", "b"))
        self.assertEqual(plan.prune, ("c",))
        self.assertEqual(plan.kept_bytes + plan.reclaimed_bytes, 66)
        self.assertEqual(plan.reclaimed_bytes, 33)

    def test_single_unprotected_artifact_is_pruned_with_its_size(self) -> None:
        plan = plan_retention([art("only", BASE, 123)], RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ("only",))
        self.assertEqual(plan.reclaimed_bytes, 123)
        self.assertEqual(plan.kept_bytes, 0)

    def test_zero_size_artifacts_reclaim_zero(self) -> None:
        plan = plan_retention([art("z", BASE, 0)])
        self.assertEqual(plan.prune, ("z",))
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
