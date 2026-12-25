import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_108 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: list[Artifact]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("march", 2026, 3, 1, 10),
            # 2026-03-01 01:30 +05:00 is 2026-02-28 20:30 UTC, i.e. February.
            art("feb-offset", 2026, 3, 1, 1, 30, tz=plus_five),
            art("feb-older", 2026, 2, 27),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["march", "feb-offset"])
        self.assertEqual(names(plan.prune), ["feb-older"])

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("utc-noon", 2026, 5, 1, 12),
            # 05:00 -08:00 is 13:00 UTC, so it is newer than utc-noon.
            art("pst-five", 2026, 5, 1, 5, tz=minus_eight),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["pst-five"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            art("h11", 2026, 4, 2, 11, 0, 0),
            art("h10-late", 2026, 4, 2, 10, 59, 59),
            art("h10-early", 2026, 4, 2, 10, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10-late"])
        self.assertEqual(names(plan.prune), ["h10-early"])

    def test_day_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("d3", 2026, 4, 3, 0, 0, 0),
            art("d2-late", 2026, 4, 2, 23, 59, 59),
            art("d2-early", 2026, 4, 2, 1),
            art("d1", 2026, 4, 1, 12),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d3", "d2-late"])
        self.assertEqual(names(plan.prune), ["d2-early", "d1"])

    def test_iso_week_boundary_between_sunday_and_monday(self) -> None:
        artifacts = [
            art("monday", 2026, 6, 8, 0, 0),  # Monday, ISO week 24
            art("sunday", 2026, 6, 7, 23, 59),  # Sunday, ISO week 23
            art("saturday", 2026, 6, 6, 12),  # ISO week 23
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["saturday"])

    def test_iso_week_spans_new_year(self) -> None:
        artifacts = [
            art("jan1", 2027, 1, 1, 9),  # Friday, ISO 2026-W53
            art("dec31", 2026, 12, 31, 9),  # Thursday, ISO 2026-W53
            art("dec27", 2026, 12, 27, 9),  # Sunday, ISO 2026-W52
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1", "dec27"])
        self.assertEqual(names(plan.prune), ["dec31"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jun1", 2026, 6, 1, 0, 0, 0),
            art("may31", 2026, 5, 31, 23, 59, 59),
            art("may1", 2026, 5, 1),
            art("apr", 2026, 4, 15),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jun1", "may31"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(200)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        newest = plan.keep[0]
        self.assertEqual(newest.name, "b199")
        self.assertEqual(plan.reasons["b199"], ["latest", "hourly", "daily", "weekly", "monthly"])
        self.assertEqual(plan.reasons["b198"], ["hourly"])
        tiers = [reason for reasons in plan.reasons.values() for reason in reasons]
        for tier, count in (("hourly", 2), ("daily", 3), ("weekly", 2), ("monthly", 2)):
            self.assertEqual(tiers.count(tier), count)
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertFalse(set(names(plan.keep)) & set(names(plan.prune)))

    def test_fewer_buckets_than_count_keeps_all_buckets(self) -> None:
        artifacts = [art("a", 2026, 1, 1, 1), art("b", 2026, 1, 1, 2)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=10, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b", "a"])
        self.assertEqual(plan.prune, [])


class TestSafetyFloor(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art("new", 2026, 7, 4),
            art("mid", 2026, 7, 3),
            art("old-pinned", 2026, 1, 1, pinned=True),
            art("oldest", 2025, 1, 1),
        ]

    def test_zero_counts_still_keep_latest_and_pinned(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["new", "mid", "old-pinned"])
        self.assertEqual(names(plan.prune), ["oldest"])
        self.assertEqual(plan.reasons["old-pinned"], ["pinned"])
        self.assertEqual(plan.protected, frozenset({"new", "mid", "old-pinned"}))

    def test_default_policy_keeps_latest_one(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new", "old-pinned"])

    def test_pinned_kept_without_any_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])

    def test_pinned_overrides_bucket_that_already_has_a_newer_artifact(self) -> None:
        artifacts = [
            art("hour-new", 2026, 8, 1, 10, 30),
            art("hour-old-pinned", 2026, 8, 1, 10, 5, pinned=True),
            art("hour-old", 2026, 8, 1, 10, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["hour-new", "hour-old-pinned"])
        self.assertEqual(names(plan.prune), ["hour-old"])

    def test_floor_larger_than_inventory_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, [])
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_and_retained_bytes(self) -> None:
        artifacts = [
            art("keep", 2026, 9, 2, size=1_000),
            art("pinned", 2026, 9, 1, size=5_000, pinned=True),
            art("drop-a", 2026, 8, 31, size=2_048),
            art("drop-b", 2026, 8, 30, size=4_096),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop-a", "drop-b"])
        self.assertEqual(plan.reclaimed_bytes, 6_144)
        self.assertEqual(plan.retained_bytes, 6_000)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ([], [], 0))


class TestVerifyPlan(unittest.TestCase):
    def test_tampered_plan_deleting_pinned_artifact_is_rejected(self) -> None:
        pinned = art("pinned", 2026, 1, 1, pinned=True)
        plan = RetentionPlan(keep=[], prune=[pinned], reasons={})
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan, [pinned])

    def test_tampered_plan_deleting_protected_artifact_is_rejected(self) -> None:
        latest = art("latest", 2026, 1, 1)
        plan = RetentionPlan(keep=[], prune=[latest], reasons={}, protected=frozenset({"latest"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan, [latest])

    def test_artifact_both_kept_and_pruned_is_rejected(self) -> None:
        a = art("a", 2026, 1, 1)
        plan = RetentionPlan(keep=[a], prune=[a], reasons={"a": ["daily"]})
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan, [a])


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                RetentionPolicy(**{field: -1})

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", 2026, 1, 1, size=-1)


if __name__ == "__main__":
    unittest.main()
