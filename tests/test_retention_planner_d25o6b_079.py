import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_079 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def _art(name, iso, size=1, pinned=False):
    return Artifact(name=name, created_at=datetime.fromisoformat(iso), size_bytes=size, pinned=pinned)


def _names(artifacts):
    return sorted(a.name for a in artifacts)


class TestArtifactValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, 0, 0))

    def test_non_datetime_rejected(self):
        with self.assertRaises(TypeError):
            Artifact("a", "2026-01-01T00:00:00+00:00")

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("", datetime(2026, 1, 1, tzinfo=UTC))

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1, tzinfo=UTC), size_bytes=-1)

    def test_bool_size_rejected(self):
        with self.assertRaises(TypeError):
            Artifact("a", datetime(2026, 1, 1, tzinfo=UTC), size_bytes=True)


class TestPolicyValidation(unittest.TestCase):
    def test_defaults(self):
        policy = RetentionPolicy()
        self.assertEqual((policy.hourly, policy.daily, policy.weekly, policy.monthly), (0, 0, 0, 0))
        self.assertEqual(policy.min_latest, 1)

    def test_negative_count_rejected(self):
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            with self.subTest(field=field_name):
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{field_name: -1})

    def test_non_int_count_rejected(self):
        with self.assertRaises(TypeError):
            RetentionPolicy(daily=1.5)
        with self.assertRaises(TypeError):
            RetentionPolicy(weekly=True)

    def test_wrong_policy_type_rejected(self):
        with self.assertRaises(TypeError):
            plan_retention([], {"daily": 1})


class TestPlanRetentionInputs(unittest.TestCase):
    def test_empty_input(self):
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, [])
        self.assertEqual(plan.prune, [])
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_duplicate_name_rejected(self):
        items = [_art("a", "2026-01-01T00:00:00+00:00"), _art("a", "2026-01-02T00:00:00+00:00")]
        with self.assertRaises(ValueError):
            plan_retention(items, RetentionPolicy())

    def test_non_artifact_rejected(self):
        with self.assertRaises(TypeError):
            plan_retention(["a"], RetentionPolicy())

    def test_accepts_generator(self):
        items = (_art(f"a{i}", f"2026-01-0{i}T00:00:00+00:00") for i in range(1, 4))
        plan = plan_retention(items, RetentionPolicy(daily=10))
        self.assertEqual(_names(plan.keep), ["a1", "a2", "a3"])


class TestBucketClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        items = [
            _art("h10a", "2026-03-02T10:05:00+00:00"),
            _art("h10b", "2026-03-02T10:30:00+00:00"),
            _art("h10c", "2026-03-02T10:59:59+00:00"),
            _art("h09", "2026-03-02T09:15:00+00:00"),
            _art("h08", "2026-03-02T08:00:00+00:00"),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(_names(plan.keep), ["h09", "h10c"])
        self.assertEqual(_names(plan.prune), ["h08", "h10a", "h10b"])

    def test_daily_boundary_at_utc_midnight(self):
        items = [
            _art("d02late", "2026-03-02T23:59:59+00:00"),
            _art("d03early", "2026-03-03T00:00:00+00:00"),
            _art("d01", "2026-03-01T12:00:00+00:00"),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(_names(plan.keep), ["d02late", "d03early"])
        self.assertEqual(_names(plan.prune), ["d01"])

    def test_weekly_boundary_iso_monday(self):
        # 2026-01-11 is a Sunday (end of ISO week 1); 2026-01-12 is the Monday after.
        items = [
            _art("sun", "2026-01-11T23:59:59+00:00"),
            _art("mon", "2026-01-12T00:00:00+00:00"),
            _art("prev", "2026-01-04T12:00:00+00:00"),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(_names(plan.keep), ["mon", "sun"])
        self.assertEqual(_names(plan.prune), ["prev"])

    def test_monthly_boundary(self):
        items = [
            _art("jan31", "2026-01-31T23:00:00+00:00"),
            _art("feb01", "2026-02-01T00:00:00+00:00"),
            _art("jan01", "2026-01-01T00:00:00+00:00"),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(_names(plan.keep), ["feb01", "jan31"])
        self.assertEqual(_names(plan.prune), ["jan01"])

    def test_combined_granularities_union(self):
        base = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
        items = [_art(f"n{i}", (base - timedelta(days=i)).isoformat()) for i in range(10)]
        plan = plan_retention(items, RetentionPolicy(daily=2, weekly=1, min_latest=0))
        # Daily keeps n0, n1. Weekly keeps the newest artifact in the newest week, n0.
        self.assertEqual(_names(plan.keep), ["n0", "n1"])
        self.assertEqual(len(plan.prune), 8)

    def test_zero_counts_keep_only_latest_floor(self):
        items = [_art(f"a{i}", f"2026-01-0{i + 1}T00:00:00+00:00") for i in range(4)]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(_names(plan.keep), ["a2", "a3"])
        self.assertEqual(_names(plan.prune), ["a0", "a1"])

    def test_keep_ordered_newest_first(self):
        items = [_art("old", "2026-01-01T00:00:00+00:00"), _art("new", "2026-02-01T00:00:00+00:00")]
        plan = plan_retention(items, RetentionPolicy(monthly=5))
        self.assertEqual([a.name for a in plan.keep], ["new", "old"])


class TestSafetyFloorAndPins(unittest.TestCase):
    def test_latest_floor_kept_with_zero_counts(self):
        items = [_art("a", "2026-01-01T00:00:00+00:00"), _art("b", "2026-01-02T00:00:00+00:00")]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(_names(plan.keep), ["b"])

    def test_floor_larger_than_input_keeps_everything(self):
        items = [_art("a", "2026-01-01T00:00:00+00:00"), _art("b", "2026-01-02T00:00:00+00:00")]
        plan = plan_retention(items, RetentionPolicy(min_latest=10))
        self.assertEqual(_names(plan.keep), ["a", "b"])
        self.assertEqual(plan.prune, [])

    def test_pinned_kept_with_all_zero_counts(self):
        items = [
            _art("old-pinned", "2025-01-01T00:00:00+00:00", pinned=True),
            _art("old", "2025-01-02T00:00:00+00:00"),
            _art("new", "2026-01-02T00:00:00+00:00"),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=0))
        self.assertEqual(_names(plan.keep), ["old-pinned"])
        self.assertEqual(_names(plan.prune), ["new", "old"])

    def test_pinned_artifact_occupies_its_bucket(self):
        # The pinned day-3 artifact fills one of the two daily slots, so day 1
        # falls outside the window and is pruned; the pin itself is kept.
        items = [
            _art("pin", "2026-03-03T10:00:00+00:00", pinned=True),
            _art("d2", "2026-03-02T10:00:00+00:00"),
            _art("d1", "2026-03-01T10:00:00+00:00"),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(_names(plan.keep), ["d2", "pin"])
        self.assertEqual(_names(plan.prune), ["d1"])

    def test_pinned_protected_even_when_bucket_would_drop_it(self):
        items = [
            _art("new", "2026-03-02T10:00:00+00:00"),
            _art("same-day-pinned", "2026-03-02T09:00:00+00:00", pinned=True),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(_names(plan.keep), ["new", "same-day-pinned"])
        self.assertEqual(plan.prune, [])

    def test_no_protected_artifact_ever_pruned(self):
        items = []
        for i in range(30):
            items.append(
                _art(
                    f"x{i:02d}",
                    (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=7 * i)).isoformat(),
                    size=i + 1,
                    pinned=(i % 9 == 0),
                )
            )
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, min_latest=2),
            RetentionPolicy(min_latest=4),
        ):
            with self.subTest(policy=policy):
                plan = plan_retention(items, policy)
                pruned = {a.name for a in plan.prune}
                for artifact in items:
                    if artifact.pinned:
                        self.assertNotIn(artifact.name, pruned)
                newest = sorted(items, key=lambda a: a.created_at, reverse=True)[: policy.min_latest]
                for artifact in newest:
                    self.assertNotIn(artifact.name, pruned)
                self.assertEqual(len(plan.keep) + len(plan.prune), len(items))


class TestTimezones(unittest.TestCase):
    def test_offset_timestamp_bucketed_in_utc(self):
        # 2026-03-02 23:30 at -05:00 is 2026-03-03 04:30 UTC, so it is the newer day.
        items = [
            _art("offset", "2026-03-02T23:30:00-05:00"),
            _art("utc-day2", "2026-03-02T12:00:00+00:00"),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(_names(plan.keep), ["offset", "utc-day2"])
        plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(_names(plan.keep), ["offset"])
        self.assertEqual(_names(plan.prune), ["utc-day2"])

    def test_naive_timestamp_rejected_in_planner_path(self):
        with self.assertRaises(ValueError):
            _art("naive", "2026-03-02T10:00:00")

    def test_ordering_uses_instant_not_wall_clock(self):
        # Wall-clock 10:00 at +02:00 (08:00 UTC) is older than 09:00 UTC.
        items = [
            _art("earlier-instant", "2026-03-02T10:00:00+02:00"),
            _art("later-instant", "2026-03-02T09:00:00+00:00"),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(_names(plan.keep), ["later-instant"])


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self):
        items = [
            _art("a", "2026-01-01T00:00:00+00:00", size=100),
            _art("b", "2026-01-02T00:00:00+00:00", size=250),
            _art("c", "2026-01-03T00:00:00+00:00", size=1000),
            _art("pinned", "2025-06-01T00:00:00+00:00", size=5000, pinned=True),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(_names(plan.prune), ["a", "b"])
        self.assertEqual(plan.reclaimed_bytes, 350)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self):
        items = [_art("a", "2026-01-01T00:00:00+00:00", size=42)]
        plan = plan_retention(items, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_reclaimed_bytes_default_plan(self):
        self.assertEqual(RetentionPlan().reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
