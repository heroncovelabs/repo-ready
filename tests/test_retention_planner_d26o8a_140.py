import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_140 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTierClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10-a", at(2026, 3, 1, 10, 5)),
            art("h10-b", at(2026, 3, 1, 10, 55)),
            art("h11", at(2026, 3, 1, 11, 0)),
            art("h12", at(2026, 3, 1, 12, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h12", "h11", "h10-b"})
        self.assertEqual(names(plan.prune), {"h10-a"})

    def test_daily_count_limits_buckets(self) -> None:
        artifacts = [art(f"d{day}", at(2026, 3, day, 9)) for day in range(1, 6)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d5", "d4"})
        self.assertEqual(plan.reasons["d5"], ("daily",))

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        # 2026-03-01 is a Sunday, 2026-03-02 a Monday.
        artifacts = [
            art("sat", at(2026, 2, 28, 12)),
            art("sun", at(2026, 3, 1, 23, 59, 59)),
            art("mon", at(2026, 3, 2, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_boundary_and_tiers_combine(self) -> None:
        artifacts = [
            art("jan-end", at(2026, 1, 31, 23, 59, 59)),
            art("feb-start", at(2026, 2, 1, 0, 0, 0)),
            art("feb-mid", at(2026, 2, 15)),
            art("mar", at(2026, 3, 10)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, monthly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb-mid", "jan-end"})
        self.assertEqual(plan.reasons["mar"], ("daily", "monthly"))
        self.assertEqual(names(plan.prune), {"feb-start"})

    def test_day_boundary_is_exact(self) -> None:
        artifacts = [
            art("before", at(2026, 3, 1, 23, 59, 59, 999999)),
            art("midnight", at(2026, 3, 2, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "midnight"})

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 3, 1) + timedelta(hours=7 * i)) for i in range(20)]
        policy = RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_buckets(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # 2026-03-02 02:00+05:00 is 2026-03-01 21:00 UTC: same UTC day as "utc".
        artifacts = [
            art("utc", at(2026, 3, 1, 22)),
            art("offset", at(2026, 3, 2, 2, tz=plus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), {"utc"})
        self.assertEqual(names(plan.prune), {"offset"})

    def test_ordering_uses_absolute_instant(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("utc-noon", at(2026, 3, 1, 12)),
            art("pst-morning", at(2026, 3, 1, 9, tz=minus_eight)),  # 17:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"pst-morning"})

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 3, 1), 1)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [art(f"b{i}", at(2026, 3, 1, i), size=10 * (i + 1)) for i in range(6)]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b5"})

    def test_pinned_artifacts_override_zero_counts(self) -> None:
        artifacts = [*self.artifacts, art("release", at(2025, 1, 1), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release"})
        self.assertEqual(plan.reasons["release"], ("pinned",))

    def test_pinned_inside_pruned_bucket_is_kept(self) -> None:
        artifacts = [
            art("old-pinned", at(2026, 3, 1, 10, 1), pinned=True),
            art("new", at(2026, 3, 1, 10, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned", "new"})
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        artifacts = [
            art(f"x{i}", at(2026, 1, 1) + timedelta(hours=13 * i), pinned=i % 7 == 0)
            for i in range(60)
        ]
        for counts in [(0, 0, 0, 0), (3, 2, 1, 1), (24, 7, 4, 12)]:
            for floor in (0, 1, 5):
                policy = RetentionPolicy(*counts, keep_latest=floor)
                plan = plan_retention(artifacts, policy)
                self.assertFalse(any(a.pinned for a in plan.prune))
                self.assertFalse(names(plan.prune) & plan.protected)
                self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("pinned", at(2026, 3, 1), pinned=True)
        floor = art("floor", at(2026, 3, 2))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"floor"})))

    def test_invalid_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            Artifact("neg", at(2026, 3, 1), -1)
        dup = art("same", at(2026, 3, 1))
        with self.assertRaises(ValueError):
            plan_retention([dup, art("same", at(2026, 3, 2))], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 3, 3), size=1_000),
            art("pinned", at(2026, 3, 1), size=5_000, pinned=True),
            art("drop-a", at(2026, 3, 2), size=250),
            art("drop-b", at(2026, 2, 1), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop-a", "drop-b"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", at(2026, 3, 1), size=42)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
