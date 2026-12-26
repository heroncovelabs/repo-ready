import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7b_140 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
EST = timezone(timedelta(hours=-5))


def art(name: str, *when: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=tz), size, pinned)


def kept(plan: RetentionPlan) -> list[str]:
    return [a.name for a in plan.keep]


def pruned(plan: RetentionPlan) -> list[str]:
    return [a.name for a in plan.prune]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        naive = Artifact("a", datetime(2026, 3, 1, 12), 10)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())

    def test_buckets_use_utc_not_local_offset(self) -> None:
        # b is 22:00 on Mar 1 in EST but 03:00 on Mar 2 in UTC.
        artifacts = [
            art("a", 2026, 3, 2, 1),
            art("b", 2026, 3, 1, 22, tz=EST),
            art("c", 2026, 3, 1, 20),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(kept(plan), ["b", "c"])
        self.assertEqual(pruned(plan), ["a"])

    def test_ordering_compares_absolute_instants(self) -> None:
        # 12:00 EST is 17:00 UTC, so it is newer than 16:00 UTC.
        artifacts = [art("utc", 2026, 3, 1, 16), art("est", 2026, 3, 1, 12, tz=EST)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(kept(plan), ["est"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h11-late", 2026, 3, 1, 11, 59, 59),
            art("h11-early", 2026, 3, 1, 11, 0, 0),
            art("h10-late", 2026, 3, 1, 10, 59, 59),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(kept(plan), ["h11-late", "h10-late"])
        self.assertEqual(pruned(plan), ["h11-early"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d2-midnight", 2026, 3, 2, 0, 0, 0),
            art("d1-last", 2026, 3, 1, 23, 59, 59),
            art("d1-first", 2026, 3, 1, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(kept(plan), ["d2-midnight", "d1-last"])

    def test_weekly_boundary_starts_monday(self) -> None:
        # 2026-03-01 is a Sunday, 2026-03-02 a Monday.
        artifacts = [
            art("mon", 2026, 3, 2, 0),
            art("sun", 2026, 3, 1, 23),
            art("sat", 2026, 2, 28, 12),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(kept(plan), ["mon", "sun"])

    def test_weekly_bucket_spans_iso_year_end(self) -> None:
        # 2026-12-31 and 2027-01-01 both fall in ISO week 2026-W53.
        artifacts = [
            art("jan1", 2027, 1, 1, 9),
            art("dec31", 2026, 12, 31, 9),
            art("dec27", 2026, 12, 27, 9),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(kept(plan), ["jan1", "dec27"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb1", 2026, 2, 1, 0),
            art("jan31", 2026, 1, 31, 23, 59),
            art("jan1", 2026, 1, 1, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(kept(plan), ["feb1", "jan31"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 3, 31, 18, tzinfo=UTC)
        artifacts = [
            Artifact(f"build-{i:03d}", start - timedelta(hours=6 * i), 10) for i in range(240)
        ]
        policy = RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        reasons = plan.reasons
        self.assertEqual(
            [n for n, why in reasons.items() if "hourly" in why],
            ["build-000", "build-001", "build-002"],
        )
        # Newest per day: Mar 31, Mar 30, Mar 29.
        self.assertEqual(
            [n for n, why in reasons.items() if "daily" in why],
            ["build-000", "build-004", "build-008"],
        )
        # Mar 31 is a Tuesday: week starts Mar 30; previous week ends Sun Mar 29 18:00.
        self.assertEqual(
            [n for n, why in reasons.items() if "weekly" in why],
            ["build-000", "build-008"],
        )
        # Previous month ends Feb 28 18:00, i.e. 31 days * 4 builds back.
        self.assertEqual(
            [n for n, why in reasons.items() if "monthly" in why],
            ["build-000", "build-124"],
        )
        self.assertEqual(
            kept(plan),
            ["build-000", "build-001", "build-002", "build-004", "build-008", "build-124"],
        )
        self.assertEqual(len(plan.keep) + len(plan.prune), 240)

    def test_input_order_does_not_change_plan(self) -> None:
        artifacts = [art(f"a{i}", 2026, 3, 1 + i, 12) for i in range(10)]
        policy = RetentionPolicy(daily=3, weekly=1, keep_latest=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


class TestSafetyRules(unittest.TestCase):
    def test_safety_floor_with_zero_counts(self) -> None:
        artifacts = [art(f"a{i}", 2026, 3, 1, i) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(kept(plan), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_zero_floor_and_counts_prunes_unpinned(self) -> None:
        artifacts = [art("a", 2026, 3, 1), art("b", 2026, 3, 2)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(pruned(plan), ["b", "a"])

    def test_pinned_artifact_survives_zero_counts(self) -> None:
        artifacts = [
            art("old-release", 2025, 1, 1, pinned=True),
            art("mid", 2026, 1, 1),
            art("new", 2026, 3, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(kept(plan), ["old-release"])
        self.assertIn("old-release", plan.protected)
        self.assertEqual(plan.reasons["old-release"], ("pinned",))

    def test_pinned_overrides_tier_selection(self) -> None:
        # The pinned build is not the newest of its day, so the daily tier skips it.
        artifacts = [
            art("day-late", 2026, 3, 1, 20),
            art("day-early", 2026, 3, 1, 8, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(kept(plan), ["day-late", "day-early"])
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i}", start - timedelta(hours=5 * i), 1, pinned=i % 7 == 0)
            for i in range(200)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, keep_latest=1),
        ):
            plan = plan_retention(artifacts, policy)
            pruned_names = set(pruned(plan))
            self.assertFalse(pruned_names & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", 2026, 3, 1, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("latest", 2026, 3, 1)
        bad = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("new", 2026, 3, 3, size=1_000),
            art("mid", 2026, 3, 2, size=2_500),
            art("old", 2026, 3, 1, size=4_000),
            art("pinned", 2026, 2, 1, size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(pruned(plan), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", 2026, 3, 1, size=500)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 3, 1), art("a", 2026, 3, 2)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 3, 1, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
