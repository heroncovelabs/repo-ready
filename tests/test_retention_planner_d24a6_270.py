import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_270 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", at(2026, 1, 1), size=-1)

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("a", at(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_plan_refuses_to_prune_pinned(self) -> None:
        pinned = art("a", at(2026, 1, 1), pinned=True)
        with self.assertRaises(ValueError):
            RetentionPlan(keep=(), prune=(pinned,))

    def test_plan_refuses_to_prune_protected(self) -> None:
        artifact = art("a", at(2026, 1, 1))
        with self.assertRaises(ValueError):
            RetentionPlan(keep=(), prune=(artifact,), protected=frozenset({"a"}))


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", at(2026, 3, 1, 10, 5)),
            art("h10b", at(2026, 3, 1, 10, 55)),
            art("h11", at(2026, 3, 1, 11, 0)),
            art("h09", at(2026, 3, 1, 9, 59, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a", "h09"])

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", at(2026, 3, 1, 23, 59, 59)),
            art("after", at(2026, 3, 2, 0, 0, 0)),
            art("earlier", at(2026, 3, 1, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["earlier"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-03-08 is a Sunday and 2026-03-09 a Monday: different ISO weeks.
        artifacts = [
            art("sun", at(2026, 3, 8, 23)),
            art("mon", at(2026, 3, 9, 1)),
            art("sat", at(2026, 3, 7, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_weekly_spans_year_boundary(self) -> None:
        # 2025-12-29 and 2026-01-01 share ISO week 2026-W01.
        artifacts = [art("dec29", at(2025, 12, 29)), art("jan01", at(2026, 1, 1))]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan01"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", at(2026, 1, 31, 23, 59)),
            art("feb01", at(2026, 2, 1)),
            art("jan01", at(2026, 1, 1)),
            art("dec", at(2025, 12, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb01", "jan31"])
        self.assertEqual(names(plan.prune), ["jan01", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        # Every 6 hours back from Tuesday 2026-03-10 12:00 UTC to 2026-02-28 18:00.
        start = at(2026, 3, 10, 12)
        artifacts = [art(f"b{i}", start - timedelta(hours=6 * i)) for i in range(40)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(
            plan.reasons,
            {
                "b0": ("latest", "hourly", "daily", "weekly", "monthly"),
                "b1": ("hourly",),
                "b3": ("daily",),  # Monday 18:00
                "b7": ("daily", "weekly"),  # Sunday 18:00, newest of ISO week 10
                "b39": ("monthly",),  # 2026-02-28 18:00
            },
        )
        self.assertEqual(len(plan.prune), 35)

    def test_zero_counts_keep_only_latest_floor(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 3, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))

    def test_zero_everything_prunes_all_unpinned(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 3, 1, i)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 3)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus2 = timezone(timedelta(hours=2))
        # 2026-03-02 01:30 +02:00 is 2026-03-01 23:30 UTC: same UTC day as "utc".
        artifacts = [
            art("offset", at(2026, 3, 2, 1, 30, tz=plus2)),
            art("utc", at(2026, 3, 1, 10)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["offset"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus5 = timezone(timedelta(hours=-5))
        # 08:00 -05:00 is 13:00 UTC, newer than 12:00 UTC.
        artifacts = [
            art("utc", at(2026, 3, 1, 12)),
            art("east", at(2026, 3, 1, 8, tz=minus5)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["east"])


class TestPinned(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("old", at(2020, 1, 1), pinned=True),
            art("new", at(2026, 3, 1)),
            art("mid", at(2024, 6, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old"])
        self.assertEqual(plan.reasons["old"], ("pinned",))
        self.assertIn("old", plan.protected)

    def test_pinned_newest_counts_toward_floor(self) -> None:
        artifacts = [
            art("pinned", at(2026, 3, 3), pinned=True),
            art("b2", at(2026, 3, 2)),
            art("b1", at(2026, 3, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["pinned", "b2"])
        self.assertEqual(plan.reasons["pinned"], ("pinned", "latest"))

    def test_no_pinned_or_protected_artifact_ever_pruned(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            art(f"b{i}", start + timedelta(hours=7 * i), pinned=i % 9 == 0) for i in range(200)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=4, daily=2, weekly=1, monthly=1, keep_latest=1),
        ):
            plan = plan_retention(artifacts, policy)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertFalse(plan.protected & set(names(plan.prune)))
            self.assertEqual(len(plan.keep) + len(plan.prune), 200)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 3, 3), size=1_000),
            art("pin", at(2026, 3, 1), size=5_000, pinned=True),
            art("drop1", at(2026, 3, 2), size=250),
            art("drop2", at(2026, 2, 28), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 3, i + 1), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
