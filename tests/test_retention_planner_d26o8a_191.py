import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_191 import (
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
    return [artifact.name for artifact in artifacts]


class TestBucketing(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", at(2026, 5, 1, 10, 5), 1),
            Artifact("b", at(2026, 5, 1, 10, 59), 1),
            Artifact("c", at(2026, 5, 1, 11, 0), 1),
            Artifact("d", at(2026, 5, 1, 9, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])

    def test_day_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            Artifact("late", at(2026, 5, 1, 23, 59, 59), 1),
            Artifact("early", at(2026, 5, 2, 0, 0, 0), 1),
            Artifact("earlier", at(2026, 5, 1, 12, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])
        self.assertEqual(names(plan.prune), ["earlier"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        artifacts = [
            Artifact("mon", at(2026, 5, 4, 0, 0), 1),  # Monday, ISO week 19
            Artifact("sun", at(2026, 5, 3, 23, 0), 1),  # Sunday, ISO week 18
            Artifact("sat", at(2026, 5, 2, 12, 0), 1),  # Saturday, ISO week 18
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_weekly_across_iso_year_boundary(self) -> None:
        artifacts = [
            Artifact("2027-w1", at(2027, 1, 4, 1, 0), 1),
            Artifact("2026-w53", at(2027, 1, 3, 1, 0), 1),  # still ISO week 53 of 2026
            Artifact("2026-w53-older", at(2026, 12, 28, 1, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["2027-w1", "2026-w53"])

    def test_month_boundary(self) -> None:
        artifacts = [
            Artifact("mar", at(2026, 3, 1, 0, 0), 1),
            Artifact("feb-end", at(2026, 2, 28, 23, 59), 1),
            Artifact("feb-start", at(2026, 2, 1, 0, 0), 1),
            Artifact("jan", at(2026, 1, 15), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb-end"])
        self.assertEqual(names(plan.prune), ["feb-start", "jan"])

    def test_combined_gfs_policy_and_reasons(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(240)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=4, daily=7, weekly=4, monthly=3))
        newest = artifacts[-1]
        self.assertEqual(set(plan.reasons[newest.name]), {"latest", "hourly", "daily", "weekly", "monthly"})
        self.assertEqual(sum("hourly" in why for why in plan.reasons.values()), 4)
        self.assertEqual(sum("daily" in why for why in plan.reasons.values()), 7)
        self.assertEqual(sum("weekly" in why for why in plan.reasons.values()), 4)
        self.assertEqual(sum("monthly" in why for why in plan.reasons.values()), 3)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))
        self.assertFalse(set(names(plan.keep)) & set(names(plan.prune)))

    def test_fewer_buckets_than_count_keeps_all_available(self) -> None:
        artifacts = [Artifact("only", at(2026, 5, 1), 1)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=12, keep_latest=0))
        self.assertEqual(names(plan.keep), ["only"])

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [Artifact(f"x{i}", at(2026, 5, 1, i), 1) for i in range(10)]
        policy = RetentionPolicy(hourly=3)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(reversed(artifacts), policy))


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            # 2026-05-02 03:00 +05:00 == 2026-05-01 22:00 UTC: same UTC day as "utc".
            Artifact("offset", at(2026, 5, 2, 3, 0, tz=plus_five), 1),
            Artifact("utc", at(2026, 5, 1, 21, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["offset"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            Artifact("pst", at(2026, 5, 1, 8, 0, tz=minus_eight), 1),  # 16:00 UTC
            Artifact("utc", at(2026, 5, 1, 12, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["pst"])

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 5, 1), 1)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            Artifact("new", at(2026, 5, 3), 100),
            Artifact("mid", at(2026, 5, 2), 200),
            Artifact("old-pinned", at(2026, 4, 1), 400, pinned=True),
            Artifact("old", at(2026, 3, 1), 800),
        ]

    def test_zero_counts_still_keep_latest_floor_and_pins(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["new", "old-pinned"])
        self.assertEqual(names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.protected, frozenset({"new", "old-pinned"}))

    def test_floor_of_n_keeps_n_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["new", "mid", "old-pinned"])

    def test_pinned_overrides_policy_that_would_prune(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertIn("old-pinned", names(plan.keep))
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))

    def test_all_pinned_prunes_nothing(self) -> None:
        artifacts = [Artifact(f"p{i}", at(2026, 5, 1, i), 5, pinned=True) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = Artifact("p", at(2026, 5, 1), 1, pinned=True)
        tampered = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
        with self.assertRaisesRegex(ValueError, "p"):
            verify_plan(tampered)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = Artifact("latest", at(2026, 5, 1), 1)
        tampered = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"}))
        with self.assertRaises(ValueError):
            verify_plan(tampered)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            Artifact("neg", at(2026, 5, 1), -1)
        duplicate = [Artifact("dup", at(2026, 5, 1), 1), Artifact("dup", at(2026, 5, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(duplicate, RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("new", at(2026, 5, 3), 100),
            Artifact("mid", at(2026, 5, 2), 200),
            Artifact("old-pinned", at(2026, 4, 1), 400, pinned=True),
            Artifact("old", at(2026, 3, 1), 800),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [Artifact("a", at(2026, 5, 1), 50), Artifact("b", at(2026, 6, 1), 70)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3, keep_latest=2))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
