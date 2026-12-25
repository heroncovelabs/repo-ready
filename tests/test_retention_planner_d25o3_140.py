import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_140 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestTimezones(unittest.TestCase):
    def test_offset_timestamps_are_bucketed_in_utc(self) -> None:
        # 2026-03-02 01:30 at +05:00 is 2026-03-01 20:30 UTC, the same UTC day as "b".
        plus5 = timezone(timedelta(hours=5))
        artifacts = [
            art("a", at(2026, 3, 2, 1, 30, tz=plus5)),
            art("b", at(2026, 3, 1, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"b"})
        self.assertEqual(names(plan.prune), {"a"})

    def test_newest_is_determined_by_utc_instant(self) -> None:
        minus8 = timezone(timedelta(hours=-8))
        artifacts = [
            art("local", at(2026, 3, 1, 20, 0, tz=minus8)),  # 2026-03-02 04:00 UTC
            art("utc", at(2026, 3, 2, 3, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"local"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("n", datetime(2026, 1, 1))], RetentionPolicy())


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-end", at(2026, 5, 1, 10, 59, 59)),
            art("h10-start", at(2026, 5, 1, 10, 0, 0)),
            art("h11-start", at(2026, 5, 1, 11, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-start", "h10-end"})
        self.assertEqual(plan.reasons["h10-end"], ("hourly",))

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d1-late", at(2026, 5, 1, 23, 59, 59)),
            art("d2-early", at(2026, 5, 2, 0, 0, 0)),
            art("d1-early", at(2026, 5, 1, 0, 0, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d2-early", "d1-late"})
        self.assertEqual(names(plan.prune), {"d1-early"})

    def test_weekly_boundary_follows_iso_monday(self) -> None:
        artifacts = [
            art("sun", at(2026, 5, 10, 23, 0)),  # Sunday, ISO week 19
            art("mon", at(2026, 5, 11, 1, 0)),  # Monday, ISO week 20
            art("sat", at(2026, 5, 9, 12, 0)),  # Saturday, ISO week 19
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-end", at(2026, 1, 31, 23, 59)),
            art("feb-start", at(2026, 2, 1, 0, 0)),
            art("jan-mid", at(2026, 1, 15, 12, 0)),
            art("dec", at(2025, 12, 31, 23, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-start", "jan-end"})
        self.assertEqual(names(plan.prune), {"jan-mid", "dec"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = at(2026, 6, 30, 12, 0)
        artifacts = [art(f"a{i:03d}", start - timedelta(hours=6 * i)) for i in range(200)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["a000"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a001"], ("hourly",))
        self.assertEqual(sum("daily" in r for r in plan.reasons.values()), 3)
        self.assertEqual(sum("weekly" in r for r in plan.reasons.values()), 2)
        self.assertEqual(sum("monthly" in r for r in plan.reasons.values()), 2)
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertFalse(names(plan.keep) & names(plan.prune))

    def test_input_order_does_not_matter(self) -> None:
        start = at(2026, 6, 30, 12, 0)
        artifacts = [art(f"a{i:02d}", start - timedelta(hours=5 * i)) for i in range(40)]
        policy = RetentionPolicy(hourly=3, daily=4, keep_latest=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


class TestProtection(unittest.TestCase):
    def test_zero_counts_keep_only_safety_floor(self) -> None:
        start = at(2026, 6, 30, 12, 0)
        artifacts = [art(f"a{i}", start - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a0", "a1"})
        self.assertEqual(plan.protected, frozenset({"a0", "a1"}))
        self.assertEqual(plan.reasons["a1"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("old", at(2026, 1, 1)), art("new", at(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})

    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("new", at(2026, 6, 30)),
            art("release", at(2025, 1, 1), pinned=True),
            art("old", at(2025, 6, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"release"})
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertIn("release", plan.protected)

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("d1-late", at(2026, 5, 1, 23, 0)),
            art("d1-pinned", at(2026, 5, 1, 8, 0), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"d1-late", "d1-pinned"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        pinned = art("p", at(2026, 1, 1), pinned=True)
        floor = art("f", at(2026, 1, 2))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = at(2026, 6, 30, 12, 0)
        artifacts = [
            art(f"a{i:03d}", start - timedelta(hours=7 * i), pinned=i % 13 == 0) for i in range(150)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=5),
            RetentionPolicy(hourly=4, daily=7, weekly=4, monthly=3, keep_latest=3),
        ):
            plan = plan_retention(artifacts, policy)
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [
            art("new", at(2026, 6, 3), size=1_000),
            art("mid", at(2026, 6, 2), size=2_500),
            art("old", at(2026, 6, 1), size=4_000),
            art("pin", at(2026, 5, 1), size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"mid", "old"})
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", at(2026, 6, 1), size=123)]
        self.assertEqual(plan_retention(artifacts, RetentionPolicy()).reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", at(2026, 1, 1), size=-1)], RetentionPolicy())

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("x", at(2026, 1, 1)), art("x", at(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
