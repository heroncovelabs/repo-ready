import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_334 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTierClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 3, 1, 10, 5), 10),
            Artifact("b", _at(2026, 3, 1, 10, 50), 10),
            Artifact("c", _at(2026, 3, 1, 11, 0), 10),
            Artifact("d", _at(2026, 3, 1, 9, 30), 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["c", "b"])
        self.assertEqual(_names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_daily_weekly_monthly_tiers(self) -> None:
        start = _at(2026, 1, 1, 12)
        artifacts = [
            Artifact(f"d{day:02d}", start + timedelta(days=day), 1) for day in range(60)
        ]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # Newest is 2026-03-01 (d59), a Sunday ending ISO week 9.
        self.assertEqual(plan.reasons["d59"], ("daily", "weekly", "monthly"))
        # Previous month ends Feb 28 (d58); previous ISO week ends Sunday Feb 22 (d52).
        self.assertEqual(plan.reasons["d58"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["d57"], ("daily",))
        self.assertEqual(plan.reasons["d52"], ("weekly",))
        self.assertEqual(_names(plan.keep), ["d59", "d58", "d57", "d52"])
        self.assertEqual(len(plan.prune), 56)

    def test_monthly_counts_distinct_months(self) -> None:
        artifacts = [
            Artifact("mar", _at(2026, 3, 2), 1),
            Artifact("feb-late", _at(2026, 2, 28), 1),
            Artifact("feb-early", _at(2026, 2, 1), 1),
            Artifact("jan", _at(2026, 1, 15), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=3, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mar", "feb-late", "jan"])
        self.assertEqual(_names(plan.prune), ["feb-early"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary_splits_buckets(self) -> None:
        artifacts = [
            Artifact("before", _at(2026, 3, 1, 9, 59, 59), 1),
            Artifact("after", _at(2026, 3, 1, 10, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])

    def test_midnight_boundary_splits_days(self) -> None:
        artifacts = [
            Artifact("late", _at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("early", _at(2026, 3, 2, 0, 0, 0), 1),
            Artifact("earlier", _at(2026, 3, 1, 0, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["early", "late"])
        self.assertEqual(_names(plan.prune), ["earlier"])

    def test_iso_week_boundary_monday(self) -> None:
        artifacts = [
            Artifact("sunday", _at(2026, 3, 1, 23), 1),
            Artifact("monday", _at(2026, 3, 2, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["monday"])
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["monday", "sunday"])

    def test_iso_week_spans_year_end(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [
            Artifact("dec31", _at(2026, 12, 31, 12), 1),
            Artifact("jan01", _at(2027, 1, 1, 12), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["jan01"])
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["jan01", "dec31"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-03-02 01:30+02:00 is 2026-03-01 23:30 UTC: same UTC day as "utc".
            Artifact("offset", _at(2026, 3, 2, 1, 30, tz=plus_two), 1),
            Artifact("utc", _at(2026, 3, 1, 22, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["offset"])
        self.assertEqual(_names(plan.prune), ["utc"])

    def test_ordering_uses_utc_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            Artifact("ny", _at(2026, 3, 1, 8, tz=minus_five), 1),  # 13:00 UTC
            Artifact("utc", _at(2026, 3, 1, 12), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), ["ny"])

    def test_naive_timestamp_rejected(self) -> None:
        artifacts = [Artifact("naive", datetime(2026, 3, 1, 12), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 3, 1, i), 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.reasons["a4"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_pinned_override_survives_zero_counts(self) -> None:
        artifacts = [
            Artifact("old-pinned", _at(2025, 1, 1), 100, pinned=True),
            Artifact("old", _at(2025, 6, 1), 100),
            Artifact("new", _at(2026, 3, 1), 100),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(_names(plan.prune), ["new", "old"])

    def test_pinned_does_not_consume_tier_slot_elsewhere(self) -> None:
        artifacts = [
            Artifact("pinned", _at(2026, 3, 1, 12), 1, pinned=True),
            Artifact("other", _at(2026, 3, 1, 8), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(plan.reasons["pinned"], ("pinned", "daily"))
        self.assertEqual(_names(plan.prune), ["other"])

    def test_no_protected_artifact_is_pruned(self) -> None:
        artifacts = [
            Artifact(f"a{i}", _at(2026, 1, 1) + timedelta(hours=7 * i), 1, pinned=i % 9 == 0)
            for i in range(200)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=2, keep_latest=4))
        pruned = set(_names(plan.prune))
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = Artifact("p", _at(2026, 3, 1), 1, pinned=True)
        latest = Artifact("l", _at(2026, 3, 2), 1)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep", _at(2026, 3, 3), 1_000),
            Artifact("pinned", _at(2026, 3, 1), 5_000, pinned=True),
            Artifact("drop1", _at(2026, 3, 2), 250),
            Artifact("drop2", _at(2026, 2, 1), 750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(sorted(_names(plan.prune)), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [Artifact("only", _at(2026, 3, 1), 42)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("x", _at(2026, 3, 1), 1), Artifact("x", _at(2026, 3, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("x", _at(2026, 3, 1), -1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
