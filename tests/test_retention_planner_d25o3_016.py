import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_016 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 5, 1, 10, 5),
            art("b", 2026, 5, 1, 10, 45),
            art("c", 2026, 5, 1, 11, 0),
            art("d", 2026, 5, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_combined_periods_and_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"build-{i:03d}", start + timedelta(days=i), 10) for i in range(90)
        ]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        kept = set(names(plan.keep))
        # Newest three days.
        self.assertTrue({"build-089", "build-088", "build-087"} <= kept)
        # 2026-03-31 (newest) covers the current week and month; the previous ISO
        # week ends Sunday 2026-03-29 and the previous months end Feb 28 / Jan 31.
        self.assertEqual(plan.reasons["build-089"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["build-087"], ("daily", "weekly"))
        self.assertEqual(plan.reasons["build-058"], ("monthly",))  # 2026-02-28
        self.assertEqual(plan.reasons["build-030"], ("monthly",))  # 2026-01-31
        self.assertEqual(len(plan.keep), 5)
        self.assertEqual(len(plan.keep) + len(plan.prune), 90)

    def test_fewer_buckets_than_count_keeps_all_buckets(self) -> None:
        artifacts = [art("a", 2026, 5, 1), art("b", 2026, 5, 2)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b", "a"])
        self.assertEqual(plan.prune, ())

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"x{i}", 2026, 5, 1, i) for i in range(10)]
        policy = RetentionPolicy(hourly=3, keep_latest=1)
        self.assertEqual(
            plan_retention(artifacts, policy), plan_retention(list(reversed(artifacts)), policy)
        )


class TestTimezones(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        naive = Artifact("naive", datetime(2026, 5, 1, 12), 1)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())

    def test_offsets_normalised_to_utc_for_ordering(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # 12:00+05:00 is 07:00 UTC, older than 08:00 UTC.
        artifacts = [art("east", 2026, 5, 1, 12, tz=plus_five), art("utc", 2026, 5, 1, 8)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["utc"])

    def test_offset_timestamp_falls_into_utc_month(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # Local 2026-03-01 01:00+02:00 is 2026-02-28 23:00 UTC: a February artifact.
        artifacts = [
            art("feb-early", 2026, 2, 10),
            art("mar-local", 2026, 3, 1, 1, tz=plus_two),
            art("mar", 2026, 3, 15),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "mar-local"])
        self.assertEqual(names(plan.prune), ["feb-early"])


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        artifacts = [art("late", 2026, 5, 1, 23, 59, 59), art("early", 2026, 5, 2, 0, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])

    def test_iso_week_starts_monday(self) -> None:
        artifacts = [
            art("sat", 2026, 5, 2, 12),  # Saturday
            art("sun", 2026, 5, 3, 23, 59),  # Sunday, same ISO week as Saturday
            art("mon", 2026, 5, 4, 0, 0),  # Monday, next ISO week
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_across_year_end(self) -> None:
        # 2026-12-31 (Thursday) and 2027-01-03 (Sunday) share ISO week 2026-W53.
        artifacts = [art("dec31", 2026, 12, 31), art("jan03", 2027, 1, 3)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan03"])

    def test_month_boundary(self) -> None:
        artifacts = [art("jan", 2026, 1, 31, 23, 59), art("feb", 2026, 2, 1, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb", "jan"])

    def test_hour_boundary(self) -> None:
        artifacts = [art("a", 2026, 5, 1, 9, 59, 59), art("b", 2026, 5, 1, 10, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])


class TestSafetyAndPins(unittest.TestCase):
    def test_zero_counts_still_keep_latest_floor(self) -> None:
        artifacts = [art(f"b{i}", 2026, 5, i + 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("old", 2026, 5, 1), art("new", 2026, 5, 2)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_pinned_kept_with_all_counts_zero(self) -> None:
        artifacts = [
            art("release", 2025, 1, 1, pinned=True),
            art("mid", 2026, 3, 1),
            art("head", 2026, 5, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertIn("release", plan.protected)

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("a", 2026, 5, 1, 10, 0, pinned=True),
            art("b", 2026, 5, 1, 10, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b", "a"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        pinned = art("p", 2026, 5, 1, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(ValueError):
            verify_plan(bad)
        latest = art("l", 2026, 5, 2)
        bad = RetentionPlan(keep=(), prune=(latest,), reasons={}, protected=frozenset({"l"}))
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"n{i}", start + timedelta(hours=7 * i), 1, pinned=i % 11 == 0)
            for i in range(300)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(hourly=5, daily=3, weekly=2, monthly=1, keep_latest=4),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            verify_plan(plan)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 5, 3, size=1_000),
            art("pin", 2026, 5, 1, size=5_000, pinned=True),
            art("drop1", 2026, 5, 2, size=300),
            art("drop2", 2026, 4, 30, size=700),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(sorted(names(plan.prune)), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", 2026, 5, 1, size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        a = art("dup", 2026, 5, 1)
        with self.assertRaises(ValueError):
            plan_retention([a, replace(a, created_at=a.created_at + timedelta(hours=1))], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("neg", 2026, 5, 1, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
