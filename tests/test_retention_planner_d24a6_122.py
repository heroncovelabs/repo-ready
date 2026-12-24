import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_122 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    _verify,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 1, 1, 10, 0),
            art("b", 2026, 1, 1, 10, 59),
            art("c", 2026, 1, 1, 11, 0),
            art("d", 2026, 1, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", 2026, 3, 1, 23, 59, 59),
            art("after", 2026, 3, 2, 0, 0, 0),
            art("older", 2026, 3, 1, 1, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["older"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 a Monday.
        artifacts = [
            art("monday", 2026, 1, 5, 0, 0),
            art("sunday", 2026, 1, 4, 23, 0),
            art("saturday", 2026, 1, 3, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["saturday"])

    def test_monthly_boundary_and_year_rollover(self) -> None:
        artifacts = [
            art("jan", 2027, 1, 1, 0, 0),
            art("dec-late", 2026, 12, 31, 23, 59),
            art("dec-early", 2026, 12, 1, 0, 0),
            art("nov", 2026, 11, 15, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan", "dec-late"])
        self.assertEqual(names(plan.prune), ["dec-early", "nov"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        # Every 6 hours back from Sunday 2026-05-31 12:00 UTC.
        start = datetime(2026, 5, 31, 12, tzinfo=UTC)
        artifacts = [Artifact(f"b{i}", start - timedelta(hours=6 * i), 10) for i in range(40)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0))
        self.assertEqual(
            plan.reasons,
            {
                "b0": ("hourly", "daily", "weekly", "monthly"),
                "b1": ("hourly",),
                "b3": ("daily",),  # 2026-05-30 18:00
                "b7": ("daily",),  # 2026-05-29 18:00
                "b27": ("weekly",),  # 2026-05-24 18:00, previous ISO week
            },
        )
        self.assertEqual(len(plan.prune), 35)


class TestTimezones(unittest.TestCase):
    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("local", 2026, 3, 2, 1, 30, tz=plus_two),
            art("utc", 2026, 3, 1, 22, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_naive_timestamp_rejected(self) -> None:
        naive = Artifact("naive", datetime(2026, 1, 1), 1)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art("new", 2026, 6, 3, 0, 0, size=10),
            art("mid", 2026, 6, 2, 0, 0, size=20),
            art("old-pinned", 2026, 6, 1, 0, 0, size=30, pinned=True),
            art("oldest", 2026, 5, 1, 0, 0, size=40),
        ]

    def test_zero_counts_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["new", "old-pinned"])
        self.assertEqual(names(plan.prune), ["mid", "oldest"])
        self.assertEqual(plan.reasons["new"], ("latest",))
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_pinned_overrides_even_without_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])

    def test_floor_larger_than_input_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_rejects_plan_pruning_protected_artifact(self) -> None:
        pinned = self.artifacts[2]
        bad = RetentionPlan(keep=tuple(a for a in self.artifacts if a is not pinned), prune=(pinned,))
        with self.assertRaises(RetentionSafetyError):
            _verify(self.artifacts, bad, {pinned.name})

    def test_verify_rejects_non_partition(self) -> None:
        bad = RetentionPlan(keep=tuple(self.artifacts[:2]), prune=())
        with self.assertRaises(RetentionSafetyError):
            _verify(self.artifacts, bad, set())


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 7, 2, 0, 0, size=1_000),
            art("drop-1", 2026, 7, 1, 12, 0, size=2_500),
            art("drop-2", 2026, 7, 1, 6, 0, size=500),
            art("pin", 2026, 6, 1, 0, 0, size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 3_000)
        self.assertNotIn("pin", names(plan.prune))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        a = art("dup", 2026, 1, 1, 0, 0)
        with self.assertRaises(ValueError):
            plan_retention([a, a], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", 2026, 1, 1, 0, 0, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
