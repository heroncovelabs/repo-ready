import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_a10 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)


def at(text: str) -> datetime:
    return datetime.fromisoformat(text)


def art(name: str, when: str, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, at(when), size, pinned)


def names(artifacts) -> set:
    return {item.name for item in artifacts}


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", "2024-03-10T10:05:00+00:00"),
            art("b", "2024-03-10T10:45:00+00:00"),
            art("c", "2024-03-10T11:10:00+00:00"),
            art("d", "2024-03-10T12:30:00+00:00"),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d", "c"})
        self.assertEqual(names(plan.prune), {"a", "b"})
        self.assertEqual(plan.reasons["c"], ("hourly",))

    def test_combined_gfs_counts(self) -> None:
        start = at("2024-01-01T12:00:00+00:00")
        artifacts = [
            Artifact(f"build-{day:03d}", start + timedelta(days=day), 10) for day in range(90)
        ]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # Daily: last three days.  Weekly: newest of the last two ISO weeks.
        # Monthly: newest of March, February and January.
        expected = {
            "build-089",
            "build-088",
            "build-087",
            "build-083",  # Sunday 2024-03-24, newest in the previous ISO week
            "build-059",  # 2024-02-29
            "build-030",  # 2024-01-31
        }
        self.assertEqual(names(plan.keep), expected)
        self.assertEqual(plan.reasons["build-089"], ("daily", "weekly", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 90)

    def test_keep_and_prune_ordered_newest_first(self) -> None:
        artifacts = [
            art("old", "2024-01-01T00:00:00+00:00"),
            art("new", "2024-01-03T00:00:00+00:00"),
            art("mid", "2024-01-02T00:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=0, keep_latest=0))
        self.assertEqual([item.name for item in plan.prune], ["new", "mid", "old"])

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=5))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc(self) -> None:
        # 2024-01-02 01:30 at +05:00 is 2024-01-01 20:30 UTC, the same UTC day.
        artifacts = [
            art("morning", "2024-01-01T10:00:00+00:00"),
            art("offset", "2024-01-02T01:30:00+05:00"),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"offset"})
        self.assertEqual(names(plan.prune), {"morning"})

    def test_ordering_uses_absolute_time(self) -> None:
        # Wall-clock 09:00 at -05:00 (14:00 UTC) is newer than 12:00 UTC.
        artifacts = [
            art("utc-noon", "2024-01-01T12:00:00+00:00"),
            art("eastern", "2024-01-01T09:00:00-05:00"),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"eastern"})

    def test_naive_timestamp_rejected(self) -> None:
        naive = Artifact("naive", datetime(2024, 1, 1, 12, 0), 1)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())

    def test_utc_timezone_constant_accepted(self) -> None:
        aware = Artifact("aware", datetime(2024, 1, 1, tzinfo=timezone.utc), 1)
        plan = plan_retention([aware], RetentionPolicy())
        self.assertEqual(names(plan.keep), {"aware"})


class TestBucketBoundaries(unittest.TestCase):
    def assert_boundary(self, policy_field: str, before: str, after: str) -> None:
        artifacts = [art("before", before), art("after", after)]
        one = plan_retention(artifacts, RetentionPolicy(keep_latest=0, **{policy_field: 1}))
        self.assertEqual(names(one.keep), {"after"})
        two = plan_retention(artifacts, RetentionPolicy(keep_latest=0, **{policy_field: 2}))
        self.assertEqual(names(two.keep), {"before", "after"})

    def test_hour_boundary(self) -> None:
        self.assert_boundary("hourly", "2024-01-01T10:59:59+00:00", "2024-01-01T11:00:00+00:00")

    def test_day_boundary(self) -> None:
        self.assert_boundary("daily", "2024-01-01T23:59:59+00:00", "2024-01-02T00:00:00+00:00")

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        self.assert_boundary("weekly", "2024-01-07T23:59:59+00:00", "2024-01-08T00:00:00+00:00")

    def test_month_boundary(self) -> None:
        self.assert_boundary("monthly", "2024-01-31T23:59:59+00:00", "2024-02-01T00:00:00+00:00")

    def test_same_bucket_keeps_only_newest(self) -> None:
        artifacts = [
            art("early", "2024-01-01T00:00:00+00:00"),
            art("late", "2024-01-01T23:59:59+00:00"),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"late"})

    def test_iso_week_spans_year_end(self) -> None:
        # 2024-12-30 (Monday) and 2025-01-01 share ISO week 2025-W01.
        artifacts = [
            art("dec", "2024-12-30T08:00:00+00:00"),
            art("jan", "2025-01-01T08:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan"})


class TestSafety(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("release", "2023-06-01T00:00:00+00:00", pinned=True),
            art("nightly", "2024-01-01T00:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release"})
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertIn("release", plan.protected)

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("pinned-early", "2024-01-01T01:00:00+00:00", pinned=True),
            art("late", "2024-01-01T22:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"pinned-early", "late"})
        self.assertEqual(plan.prune, ())

    def test_latest_floor_with_zero_counts(self) -> None:
        artifacts = [art(f"b{i}", f"2024-01-0{i}T00:00:00+00:00") for i in range(1, 6)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("x", "2024-01-01T00:00:00+00:00"), art("y", "2024-01-02T00:00:00+00:00")]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"y"})

    def test_protected_never_pruned(self) -> None:
        start = at("2024-01-01T00:00:00+00:00")
        artifacts = [
            Artifact(f"a{i:02d}", start + timedelta(hours=7 * i), 5, pinned=i % 7 == 0)
            for i in range(60)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, weekly=1, keep_latest=3))
        pruned = names(plan.prune)
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(item.pinned for item in plan.prune))

    def test_verify_plan_rejects_pinned_in_prune(self) -> None:
        pinned = art("p", "2024-01-01T00:00:00+00:00", pinned=True)
        plan = plan_retention([pinned], RetentionPolicy())
        tampered = dataclasses.replace(plan, keep=(), prune=(pinned,), reclaimed_bytes=100)
        with self.assertRaises(ValueError):
            verify_plan(tampered)

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        latest = art("l", "2024-01-01T00:00:00+00:00")
        plan = plan_retention([latest], RetentionPolicy(keep_latest=1))
        tampered = dataclasses.replace(plan, keep=(), prune=(latest,), reclaimed_bytes=100)
        with self.assertRaises(ValueError):
            verify_plan(tampered)


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", "2024-01-03T00:00:00+00:00", size=1_000),
            art("p1", "2024-01-02T00:00:00+00:00", size=250),
            art("p2", "2024-01-01T00:00:00+00:00", size=4_096),
            art("pin", "2023-12-01T00:00:00+00:00", size=99_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"p1", "p2"})
        self.assertEqual(plan.reclaimed_bytes, 4_346)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", "2024-01-01T00:00:00+00:00", size=512)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_plan_rejects_wrong_total(self) -> None:
        artifacts = [art("a", "2024-01-02T00:00:00+00:00"), art("b", "2024-01-01T00:00:00+00:00")]
        plan = plan_retention(artifacts, RetentionPolicy())
        with self.assertRaises(ValueError):
            verify_plan(dataclasses.replace(plan, reclaimed_bytes=0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("dup", "2024-01-01T00:00:00+00:00"), art("dup", "2024-01-02T00:00:00+00:00")]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("neg", "2024-01-01T00:00:00+00:00", size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
