import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_004 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestRetentionPolicy(unittest.TestCase):
    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_rejects_non_integer_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(weekly=True)


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 1, 1, 10, 5), 1),
            Artifact("b", _at(2026, 1, 1, 10, 50), 1),
            Artifact("c", _at(2026, 1, 1, 11, 0), 1),
            Artifact("d", _at(2026, 1, 1, 9, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"c", "b"})
        self.assertEqual(_names(plan.prune), {"a", "d"})

    def test_daily_counts_only_buckets_with_artifacts(self) -> None:
        artifacts = [
            Artifact("d1", _at(2026, 3, 1, 12), 1),
            Artifact("d5", _at(2026, 3, 5, 12), 1),
            Artifact("d9", _at(2026, 3, 9, 12), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"d9", "d5"})

    def test_combined_granularities_record_reasons(self) -> None:
        start = _at(2026, 1, 1)
        artifacts = [
            Artifact(f"day{i:02d}", start + timedelta(days=i), 10) for i in range(60)
        ]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # day59 = 2026-03-01 (Sun); newest per week: day59, day52 (Sun 02-22).
        # Newest per month: day59 (March), day58 (Feb 28).
        self.assertEqual(_names(plan.keep), {"day59", "day58", "day57", "day52"})
        self.assertEqual(plan.reasons["day59"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["day58"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["day52"], ("weekly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)

    def test_keep_and_prune_ordered_newest_first(self) -> None:
        artifacts = [Artifact(f"h{i}", _at(2026, 1, 1, i), 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual([a.name for a in plan.keep], ["h4", "h3"])
        self.assertEqual([a.name for a in plan.prune], ["h2", "h1", "h0"])

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=5))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestTimezones(unittest.TestCase):
    def test_rejects_naive_timestamps(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("n", datetime(2026, 1, 1), 1)], RetentionPolicy())

    def test_offsets_are_normalized_to_utc_buckets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-01-02 01:00+02:00 is 2026-01-01 23:00 UTC: same UTC day as "late".
        artifacts = [
            Artifact("offset", _at(2026, 1, 2, 1, tz=plus_two), 1),
            Artifact("late", _at(2026, 1, 1, 23, 30), 1),
            Artifact("early", _at(2026, 1, 1, 0, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"late"})
        self.assertEqual(_names(plan.prune), {"offset", "early"})

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            Artifact("utc", _at(2026, 1, 1, 12), 1),
            # 08:00-05:00 is 13:00 UTC, so this is the newest artifact.
            Artifact("eastern", _at(2026, 1, 1, 8, tz=minus_five), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), {"eastern"})


class TestBucketBoundaries(unittest.TestCase):
    def _kept(self, policy: RetentionPolicy, *moments: datetime) -> set[str]:
        artifacts = [Artifact(f"a{i}", moment, 1) for i, moment in enumerate(moments)]
        return _names(plan_retention(artifacts, policy).keep)

    def test_hour_boundary(self) -> None:
        kept = self._kept(
            RetentionPolicy(hourly=2, keep_latest=0),
            _at(2026, 1, 1, 9, 59, 59),
            _at(2026, 1, 1, 10, 0, 0),
        )
        self.assertEqual(kept, {"a0", "a1"})

    def test_midnight_splits_days(self) -> None:
        kept = self._kept(
            RetentionPolicy(daily=2, keep_latest=0),
            _at(2026, 1, 1, 23, 59, 59),
            _at(2026, 1, 1, 12),
            _at(2026, 1, 2, 0, 0, 0),
        )
        self.assertEqual(kept, {"a0", "a2"})

    def test_iso_week_starts_monday(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 a Monday.
        kept = self._kept(
            RetentionPolicy(weekly=2, keep_latest=0),
            _at(2026, 1, 3, 12),
            _at(2026, 1, 4, 23, 59),
            _at(2026, 1, 5, 0, 0),
        )
        self.assertEqual(kept, {"a1", "a2"})

    def test_iso_week_spans_year_boundary(self) -> None:
        # 2025-12-31 and 2026-01-01 both fall in ISO week 2026-W01.
        kept = self._kept(
            RetentionPolicy(weekly=1, keep_latest=0),
            _at(2025, 12, 31, 12),
            _at(2026, 1, 1, 12),
        )
        self.assertEqual(kept, {"a1"})

    def test_month_boundary(self) -> None:
        kept = self._kept(
            RetentionPolicy(monthly=2, keep_latest=0),
            _at(2026, 1, 15),
            _at(2026, 1, 31, 23, 59, 59),
            _at(2026, 2, 1, 0, 0, 0),
        )
        self.assertEqual(kept, {"a1", "a2"})


class TestSafetyPins(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [Artifact(f"b{i}", _at(2026, 1, 1, i), 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), {"b4", "b3"})
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_newest_artifact(self) -> None:
        artifacts = [Artifact(f"b{i}", _at(2026, 1, 1, i), 1) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(_names(plan.keep), {"b2"})

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [
            Artifact("old-release", _at(2020, 6, 1), 100, pinned=True),
            Artifact("mid", _at(2026, 1, 1), 100),
            Artifact("new", _at(2026, 1, 2), 100),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), {"old-release"})
        self.assertEqual(_names(plan.prune), {"mid", "new"})
        self.assertEqual(plan.reasons["old-release"], ("pinned",))
        self.assertIn("old-release", plan.protected)

    def test_pinned_kept_outside_gfs_window(self) -> None:
        artifacts = [Artifact(f"d{i}", _at(2026, 1, 1 + i), 1) for i in range(10)]
        artifacts.append(Artifact("pin", _at(2026, 1, 1, 6), 1, pinned=True))
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(_names(plan.keep), {"d9", "d8", "d7", "pin"})

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = Artifact("pin", _at(2026, 1, 1), 1, pinned=True)
        plan = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = Artifact("latest", _at(2026, 1, 1), 1)
        plan = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)

    def test_verify_plan_rejects_overlap(self) -> None:
        item = Artifact("x", _at(2026, 1, 1), 1)
        plan = RetentionPlan(keep=(item,), prune=(item,), protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(plan)

    def test_planned_output_never_prunes_protected(self) -> None:
        artifacts = [
            Artifact(f"a{i}", _at(2026, 1, 1) + timedelta(hours=7 * i), 1, pinned=i % 7 == 0)
            for i in range(100)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=2, keep_latest=4))
        verify_plan(plan)
        pruned = _names(plan.prune)
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep", _at(2026, 1, 3), 1_000),
            Artifact("pin", _at(2026, 1, 1), 5_000, pinned=True),
            Artifact("drop1", _at(2026, 1, 2), 300),
            Artifact("drop2", _at(2025, 12, 1), 700),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [Artifact(f"x{i}", _at(2026, 1, 1, i), 50) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("bad", _at(2026, 1, 1), -1)], RetentionPolicy())

    def test_rejects_duplicate_names(self) -> None:
        artifacts = [
            Artifact("dup", _at(2026, 1, 1), 1),
            Artifact("dup", _at(2026, 1, 2), 1),
        ]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
