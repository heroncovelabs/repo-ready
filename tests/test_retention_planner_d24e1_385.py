import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_385 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def _at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def _names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestPolicyValidation(unittest.TestCase):
    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-2)

    def test_rejects_naive_timestamps(self) -> None:
        naive = Artifact("a", datetime(2026, 1, 1, 12), 10)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())

    def test_rejects_duplicate_names_and_negative_sizes(self) -> None:
        moment = _at(2026, 1, 1)
        with self.assertRaises(ValueError):
            plan_retention([Artifact("a", moment, 1), Artifact("a", moment, 2)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([Artifact("a", moment, -1)], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # 2026-03-02 02:00 +05:00 is 2026-03-01 21:00 UTC: same UTC day as "b".
        artifacts = [
            Artifact("a", _at(2026, 3, 2, 2, tz=plus_five), 1),
            Artifact("b", _at(2026, 3, 1, 22), 1),
            Artifact("c", _at(2026, 2, 28, 23), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["b", "c"])
        self.assertEqual(_names(plan.prune), ["a"])

    def test_ordering_uses_instants_not_wall_clock(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            Artifact("early-wall-late-instant", _at(2026, 5, 1, 9, tz=minus_eight), 1),
            Artifact("late-wall-early-instant", _at(2026, 5, 1, 12), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.keep), ["early-wall-late-instant"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("h10-59", _at(2026, 1, 1, 10, 59, 59), 1),
            Artifact("h10-00", _at(2026, 1, 1, 10, 0, 0), 1),
            Artifact("h11-00", _at(2026, 1, 1, 11, 0, 0), 1),
            Artifact("h09-30", _at(2026, 1, 1, 9, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["h11-00", "h10-59"])
        self.assertEqual(_names(plan.prune), ["h10-00", "h09-30"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            Artifact("before", _at(2026, 1, 1, 23, 59, 59), 1),
            Artifact("after", _at(2026, 1, 2, 0, 0, 0), 1),
            Artifact("older", _at(2026, 1, 1, 8), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])
        self.assertEqual(_names(plan.prune), ["older"])

    def test_weekly_uses_iso_weeks_across_year_boundary(self) -> None:
        # 2026-12-27 is a Sunday (ISO week 52); 2026-12-28 starts ISO week 53;
        # 2027-01-03 is still ISO 2026-W53.
        artifacts = [
            Artifact("sun-w52", _at(2026, 12, 27, 12), 1),
            Artifact("mon-w53", _at(2026, 12, 28, 0), 1),
            Artifact("sun-w53", _at(2027, 1, 3, 23), 1),
            Artifact("mon-w01", _at(2027, 1, 4, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mon-w01", "sun-w53"])
        self.assertEqual(_names(plan.prune), ["mon-w53", "sun-w52"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            Artifact("jan-31", _at(2026, 1, 31, 23, 59), 1),
            Artifact("feb-01", _at(2026, 2, 1, 0, 0), 1),
            Artifact("jan-01", _at(2026, 1, 1), 1),
            Artifact("dec-31", _at(2025, 12, 31), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["feb-01", "jan-31"])
        self.assertEqual(_names(plan.prune), ["jan-01", "dec-31"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = _at(2026, 1, 31, 12)
        artifacts = [Artifact(f"d{i}", start - timedelta(days=i), 1) for i in range(40)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # d0 is Sat 2026-01-31; d5 is Mon 2026-01-26 (end of previous ISO week
        # is Sun d6); d31 is 2025-12-31.
        self.assertEqual(_names(plan.keep), ["d0", "d1", "d2", "d6", "d31"])
        self.assertEqual(plan.reasons["d0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d6"], ("weekly",))
        self.assertEqual(plan.reasons["d31"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)


class TestSafetyFloorAndPins(unittest.TestCase):
    def setUp(self) -> None:
        start = _at(2026, 6, 1)
        self.artifacts = [
            Artifact(f"b{i}", start - timedelta(hours=i), 100, pinned=(i == 7))
            for i in range(10)
        ]

    def test_zero_counts_still_keep_latest_and_pinned(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["b0", "b1", "b7"])
        self.assertEqual(plan.reasons["b0"], ("latest",))
        self.assertEqual(plan.reasons["b7"], ("pinned",))

    def test_default_floor_keeps_newest_artifact(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(_names(plan.keep), ["b0", "b7"])

    def test_pinned_overrides_tier_pruning(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(hourly=3, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["b0", "b1", "b2", "b7"])
        self.assertNotIn("b7", _names(plan.prune))

    def test_no_pinned_or_protected_artifact_is_pruned(self) -> None:
        for keep_latest in range(0, 12):
            plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=keep_latest))
            pruned = set(_names(plan.prune))
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertFalse(pruned & {f"b{i}" for i in range(keep_latest)})

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("new", _at(2026, 1, 3), 1_000),
            Artifact("mid", _at(2026, 1, 2), 2_500),
            Artifact("old", _at(2026, 1, 1), 4_000, pinned=True),
            Artifact("ancient", _at(2025, 12, 1), 7_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["mid", "ancient"])
        self.assertEqual(plan.reclaimed_bytes, 9_500)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [Artifact(f"a{i}", _at(2026, 1, 1 + i), 50) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
