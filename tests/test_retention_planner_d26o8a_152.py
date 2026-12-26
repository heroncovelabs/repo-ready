import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_152 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", at(2026, 1, 1, 10, 5), 1),
            Artifact("b", at(2026, 1, 1, 10, 50), 1),
            Artifact("c", at(2026, 1, 1, 11, 0), 1),
            Artifact("d", at(2026, 1, 1, 9, 59), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])

    def test_daily_weekly_monthly_tiers(self) -> None:
        start = at(2026, 3, 31, 12)
        artifacts = [Artifact(f"day{i}", start - timedelta(days=i), 10) for i in range(70)]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # 2026-03-31 is a Tuesday; previous ISO week ends Sunday 2026-03-29.
        self.assertEqual(plan.reasons["day0"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["day1"], ("daily",))
        self.assertEqual(plan.reasons["day2"], ("daily", "weekly"))
        self.assertEqual(plan.reasons["day31"], ("monthly",))  # 2026-02-28
        self.assertEqual(plan.reasons["day59"], ("monthly",))  # 2026-01-31
        self.assertEqual(len(plan.keep), 5)
        self.assertEqual(len(plan.keep) + len(plan.prune), 70)

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [Artifact(f"x{i}", at(2026, 5, 1, i), 1) for i in range(6)]
        policy = RetentionPolicy(hourly=3)
        self.assertEqual(
            plan_retention(artifacts, policy), plan_retention(list(reversed(artifacts)), policy)
        )

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([Artifact("n", datetime(2026, 1, 1), 1)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention(
                [Artifact("d", at(2026, 1, 1), 1), Artifact("d", at(2026, 1, 2), 1)],
                RetentionPolicy(),
            )
        with self.assertRaises(ValueError):
            plan_retention([Artifact("s", at(2026, 1, 1), -5)], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2026-01-02 01:30+02:00 is 2026-01-01 23:30 UTC, same UTC day as "utc".
        artifacts = [
            Artifact("utc", at(2026, 1, 1, 22), 1),
            Artifact("offset", at(2026, 1, 2, 1, 30, tz=plus_two), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["offset"])
        self.assertEqual(names(plan.prune), ["utc"])


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        artifacts = [
            Artifact("before", at(2026, 6, 1, 23, 59, 59), 1),
            Artifact("after", at(2026, 6, 2, 0, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        # 2026-06-07 is a Sunday, 2026-06-08 a Monday.
        artifacts = [
            Artifact("sun", at(2026, 6, 7, 23), 1),
            Artifact("mon", at(2026, 6, 8, 1), 1),
            Artifact("tue", at(2026, 6, 9, 1), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tue", "sun"])
        self.assertEqual(names(plan.prune), ["mon"])

    def test_month_boundary(self) -> None:
        artifacts = [
            Artifact("jan31", at(2026, 1, 31, 23, 59), 1),
            Artifact("feb1", at(2026, 2, 1, 0, 0), 1),
            Artifact("feb2", at(2026, 2, 2), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb2", "jan31"])


class TestSafety(unittest.TestCase):
    def test_pinned_survives_zero_counts(self) -> None:
        artifacts = [
            Artifact("old-pinned", at(2020, 1, 1), 100, pinned=True),
            Artifact("mid", at(2025, 1, 1), 100),
            Artifact("new", at(2026, 1, 1), 100),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_latest_floor_with_zero_counts(self) -> None:
        artifacts = [Artifact(f"b{i}", at(2026, 1, 1, i), 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))

    def test_pinned_override_within_same_bucket(self) -> None:
        artifacts = [
            Artifact("pinned", at(2026, 1, 1, 8), 1, pinned=True),
            Artifact("newer", at(2026, 1, 1, 20), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "pinned"])
        self.assertEqual(plan.prune, ())

    def test_verify_rejects_unsafe_plans(self) -> None:
        pinned = Artifact("p", at(2026, 1, 1), 1, pinned=True)
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        latest = Artifact("l", at(2026, 1, 2), 1)
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), reasons={"l": ("latest",)}))


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep", at(2026, 1, 3), 1_000),
            Artifact("drop1", at(2026, 1, 2), 250),
            Artifact("drop2", at(2026, 1, 1), 750),
            Artifact("pin", at(2025, 1, 1), 5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [Artifact(f"a{i}", at(2026, 1, 1 + i), 10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan_retention([], RetentionPolicy()).reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
