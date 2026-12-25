import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_128 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTierClassification(unittest.TestCase):
    def test_daily_keeps_newest_artifact_of_each_recent_day(self) -> None:
        artifacts = [
            art(f"d{day}-h{hour}", at(2026, 5, day, hour)) for day in range(1, 6) for hour in (8, 12, 16)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d5-h16", "d4-h16", "d3-h16"})
        self.assertEqual(len(plan.prune), len(artifacts) - 3)
        self.assertEqual(plan.reasons["d4-h16"], ("daily",))

    def test_tiers_combine_and_record_every_reason(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 1, 1) + timedelta(hours=6 * i)) for i in range(120)]
        policy = RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        newest = "a119"
        self.assertEqual(plan.reasons[newest], ("latest", "hourly", "daily", "weekly", "monthly"))
        # a119 is 2026-01-30 18:00; the previous hourly bucket is a118.
        self.assertIn("hourly", plan.reasons["a118"])
        # Newest of 2026-01-29 is a115 (18:00).
        self.assertIn("daily", plan.reasons["a115"])
        # ISO week 4 of 2026 ends Sunday 2026-01-25 18:00 (a99).
        self.assertIn("weekly", plan.reasons["a99"])
        # Only January is present, so the second monthly slot stays unused.
        self.assertEqual([n for n, why in plan.reasons.items() if "monthly" in why], [newest])
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_result_is_independent_of_input_order(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 2, 1) + timedelta(hours=5 * i)) for i in range(40)]
        policy = RetentionPolicy(hourly=3, daily=4, weekly=2, keep_latest=2)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(reversed(artifacts), policy)
        self.assertEqual(forward, backward)

    def test_empty_input_yields_empty_plan(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestUtcTimestamps(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # Local date 2026-03-01, but 2026-02-28 22:30 in UTC.
        local = art("local", at(2026, 3, 1, 0, 30, tz=plus_two))
        utc = art("utc", at(2026, 2, 28, 23, 0))
        plan = plan_retention([local, utc], RetentionPolicy(daily=2, monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"utc"})
        self.assertEqual(names(plan.prune), {"local"})

    def test_equal_instants_in_different_zones_share_a_bucket(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        east = art("east", at(2026, 4, 10, 7, 15, tz=minus_five))
        west = art("west", at(2026, 4, 10, 12, 45))
        plan = plan_retention([east, west], RetentionPolicy(hourly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"west"})

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 1, 1))], RetentionPolicy(daily=1))


class TestBucketBoundaries(unittest.TestCase):
    def kept(self, artifacts: list[Artifact], **counts: int) -> set[str]:
        return names(plan_retention(artifacts, RetentionPolicy(keep_latest=0, **counts)).keep)

    def test_hour_boundary(self) -> None:
        artifacts = [
            art("start", at(2026, 6, 1, 10, 0, 0)),
            art("end", at(2026, 6, 1, 10, 59, 59)),
            art("next", at(2026, 6, 1, 11, 0, 0)),
        ]
        self.assertEqual(self.kept(artifacts, hourly=2), {"next", "end"})

    def test_day_boundary(self) -> None:
        artifacts = [
            art("before", at(2026, 6, 1, 23, 59, 59)),
            art("midnight", at(2026, 6, 2, 0, 0, 0)),
        ]
        self.assertEqual(self.kept(artifacts, daily=1), {"midnight"})
        self.assertEqual(self.kept(artifacts, daily=2), {"midnight", "before"})

    def test_iso_week_boundary_between_sunday_and_monday(self) -> None:
        artifacts = [
            art("saturday", at(2026, 1, 3, 12)),
            art("sunday", at(2026, 1, 4, 23, 59)),
            art("monday", at(2026, 1, 5, 0, 0)),
        ]
        self.assertEqual(self.kept(artifacts, weekly=2), {"monday", "sunday"})

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jan-mid", at(2026, 1, 15)),
            art("jan-end", at(2026, 1, 31, 23, 59, 59)),
            art("feb-start", at(2026, 2, 1, 0, 0, 0)),
        ]
        self.assertEqual(self.kept(artifacts, monthly=2), {"feb-start", "jan-end"})

    def test_count_limits_distinct_buckets_not_artifacts(self) -> None:
        artifacts = [art(f"m{month}", at(2026, month, 1)) for month in range(1, 7)]
        self.assertEqual(self.kept(artifacts, monthly=3), {"m6", "m5", "m4"})


class TestSafetyAndPins(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [art(f"b{i}", at(2026, 7, 1) + timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_latest_floor_survives_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_newest_artifact(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b5"})

    def test_pinned_artifact_overrides_zero_counts(self) -> None:
        artifacts = [*self.artifacts, art("release", at(2025, 1, 1), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release"})
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertNotIn("release", names(plan.prune))

    def test_pinned_artifact_outside_every_bucket_is_kept(self) -> None:
        artifacts = [*self.artifacts, art("old-pin", at(2020, 1, 1), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, monthly=1, keep_latest=1))
        self.assertIn("old-pin", names(plan.keep))
        self.assertIn("old-pin", plan.protected)
        self.assertTrue(all(not a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        pinned = art("pinned", at(2026, 1, 1), pinned=True)
        floor = art("floor", at(2026, 1, 2))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset()))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), reasons={}, protected=frozenset({"floor"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [art(f"c{i}", at(2026, 8, 1) + timedelta(days=i), size=1000 * (i + 1)) for i in range(5)]
        artifacts.append(art("pin", at(2026, 7, 1), size=50_000, pinned=True))
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=1))
        self.assertEqual(names(plan.keep), {"c4", "c3", "pin"})
        self.assertEqual(plan.reclaimed_bytes, 1000 + 2000 + 3000)

    def test_nothing_reclaimed_when_everything_is_kept(self) -> None:
        artifacts = [art(f"k{i}", at(2026, 9, i + 1), size=7) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_or_non_integer_counts_are_rejected(self) -> None:
        for bad in ({"hourly": -1}, {"daily": 1.5}, {"keep_latest": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RetentionPolicy(**bad)

    def test_duplicate_names_and_negative_sizes_are_rejected(self) -> None:
        moment = at(2026, 1, 1)
        with self.assertRaises(ValueError):
            plan_retention([art("x", moment), art("x", moment)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("y", moment, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
