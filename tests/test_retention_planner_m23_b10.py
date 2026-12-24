import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_b10 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12))

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", utc(2026, 1, 1), size=-1)

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(
                [art("a", utc(2026, 1, 1)), art("a", utc(2026, 1, 2))],
                RetentionPolicy(),
            )


class TestTimezones(unittest.TestCase):
    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # 2026-03-01 01:00+05:00 is 2026-02-28 20:00 UTC, so both are February.
        artifacts = [
            art("feb-local", datetime(2026, 3, 1, 1, tzinfo=plus_five)),
            art("feb-utc", utc(2026, 2, 28, 10)),
            art("jan", utc(2026, 1, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb-local", "jan"])
        self.assertEqual(names(plan.prune), ["feb-utc"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("later", datetime(2026, 5, 1, 0, tzinfo=minus_eight)),  # 08:00 UTC
            art("earlier", utc(2026, 5, 1, 7)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["later"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h11", utc(2026, 4, 1, 11, 0, 0)),
            art("h10-late", utc(2026, 4, 1, 10, 59, 59)),
            art("h10-early", utc(2026, 4, 1, 10, 0, 0)),
            art("h09", utc(2026, 4, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10-late"])
        self.assertEqual(names(plan.prune), ["h10-early", "h09"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d2", utc(2026, 4, 2, 0, 0, 0)),
            art("d1-late", utc(2026, 4, 1, 23, 59, 59)),
            art("d1-early", utc(2026, 4, 1, 0, 0, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2", "d1-late"])
        self.assertEqual(names(plan.prune), ["d1-early"])

    def test_weekly_boundary_is_monday(self) -> None:
        artifacts = [
            art("mon", utc(2026, 1, 5, 0, 0)),  # Monday, ISO week 2
            art("sun", utc(2026, 1, 4, 23, 59)),  # Sunday, ISO week 1
            art("thu", utc(2026, 1, 1, 12)),  # Thursday, ISO week 1
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["thu"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb", utc(2026, 2, 1, 0, 0)),
            art("jan-end", utc(2026, 1, 31, 23, 59)),
            art("jan-mid", utc(2026, 1, 15)),
            art("dec", utc(2025, 12, 31)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb", "jan-end"])
        self.assertEqual(names(plan.prune), ["jan-mid", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = utc(2026, 3, 31, 23)
        artifacts = [art(f"a{i:02d}", start - timedelta(hours=6 * i)) for i in range(20)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=2, daily=3, weekly=2, keep_latest=0)
        )
        self.assertEqual(plan.reasons["a00"], ("hourly", "daily", "weekly"))
        self.assertEqual(plan.reasons["a01"], ("hourly",))
        # a04 is 2026-03-30 23:00, the newest of the second day.
        self.assertEqual(plan.reasons["a04"], ("daily",))
        # 2026-03-31 is a Tuesday; a08 (03-29 23:00, Sunday) is the newest of
        # the third day and of the prior ISO week.
        self.assertEqual(plan.reasons["a08"], ("daily", "weekly"))
        self.assertEqual(set(names(plan.keep)), {"a00", "a01", "a04", "a08"})
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"a{i}", utc(2026, 1, 1 + i)) for i in range(6)]
        policy = RetentionPolicy(daily=2, weekly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward.to_dict(), backward.to_dict())


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_only_safety_floor_and_pins(self) -> None:
        artifacts = [
            art("new", utc(2026, 6, 3)),
            art("mid", utc(2026, 6, 2)),
            art("old", utc(2026, 6, 1)),
            art("ancient", utc(2025, 1, 1), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["new", "mid", "ancient"])
        self.assertEqual(names(plan.prune), ["old"])
        self.assertEqual(plan.reasons["ancient"], ("pinned",))
        self.assertEqual(plan.reasons["new"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"new", "mid", "ancient"}))

    def test_pinned_overrides_policy(self) -> None:
        artifacts = [
            art("d3", utc(2026, 6, 3)),
            art("d2-pinned", utc(2026, 6, 2), pinned=True),
            art("d1", utc(2026, 6, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d3", "d2-pinned"])
        self.assertNotIn("d2-pinned", names(plan.prune))

    def test_keep_latest_zero_with_zero_counts_prunes_unpinned(self) -> None:
        artifacts = [art("a", utc(2026, 1, 2)), art("b", utc(2026, 1, 1), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", utc(2026, 1, 1), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = art("latest", utc(2026, 1, 1))
        bad = RetentionPlan(
            keep=(), prune=(latest,), reasons={}, protected=frozenset({"latest"})
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_generated_plans_never_prune_protected(self) -> None:
        start = utc(2026, 1, 1)
        artifacts = [
            art(f"a{i:03d}", start + timedelta(hours=7 * i), pinned=i % 13 == 0)
            for i in range(200)
        ]
        for keep_latest in (0, 1, 5):
            for counts in ((0, 0, 0, 0), (24, 7, 4, 12), (1, 1, 1, 1)):
                policy = RetentionPolicy(*counts, keep_latest=keep_latest)
                plan = plan_retention(artifacts, policy)
                verify_plan(plan)
                pruned = set(names(plan.prune))
                self.assertFalse(pruned & plan.protected)
                self.assertFalse(any(a.pinned for a in plan.prune))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", utc(2026, 6, 3), size=1_000),
            art("drop1", utc(2026, 6, 2), size=250),
            art("pinned", utc(2026, 6, 1), size=10_000, pinned=True),
            art("drop2", utc(2026, 5, 31), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)
        self.assertEqual(plan.to_dict()["reclaimed_bytes"], 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("a", utc(2026, 6, 1), size=500)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
