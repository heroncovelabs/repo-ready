import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_034 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        naive = Artifact("a", datetime(2026, 1, 1, 12), 10)
        with self.assertRaises(ValueError):
            plan_retention([naive], RetentionPolicy())

    def test_offsets_are_normalised_to_utc_buckets(self) -> None:
        # 2026-01-02 01:30+05:00 is 2026-01-01 20:30 UTC: same UTC day as "b".
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("a", 2026, 1, 2, 1, 30, tz=plus_five),
            art("b", 2026, 1, 1, 10),
            art("c", 2026, 1, 2, 3),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"c", "a"})
        self.assertEqual(names(plan.prune), {"b"})

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("wall-late", 2026, 3, 1, 23, tz=UTC),
            art("instant-late", 2026, 3, 1, 20, tz=minus_eight),  # 04:00 UTC next day
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"instant-late"})


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h10-end", 2026, 5, 1, 10, 59, 59),
            art("h11-start", 2026, 5, 1, 11, 0, 0),
            art("h11-later", 2026, 5, 1, 11, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h11-later", "h10-end"})
        self.assertEqual(plan.reasons["h11-later"], ("hourly",))

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", 2026, 5, 1, 23, 59, 59),
            art("midnight", 2026, 5, 2, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"midnight"})
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"before", "midnight"})

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sun", 2026, 6, 7, 23),  # Sunday, ISO week 23
            art("mon", 2026, 6, 8, 0),  # Monday, ISO week 24
            art("tue", 2026, 6, 9, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"tue", "sun"})

    def test_weekly_spans_year_end(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [art("dec31", 2026, 12, 31, 12), art("jan1", 2027, 1, 1, 12)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"jan1"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan-end", 2026, 1, 31, 23, 59),
            art("feb-start", 2026, 2, 1, 0, 0),
            art("feb-mid", 2026, 2, 15),
            art("mar", 2026, 3, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb-mid"})
        self.assertEqual(names(plan.prune), {"jan-end", "feb-start"})

    def test_tiers_combine(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"b{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(200)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=2, keep_latest=0))
        kept = names(plan.keep)
        # Hourly: three newest; daily: newest of three days; weekly/monthly: newest per bucket.
        self.assertTrue({"b199", "b198", "b197"} <= kept)
        self.assertIn("b195", kept)  # newest of the previous day
        self.assertEqual(plan.reasons["b199"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)
        self.assertFalse(kept & names(plan.prune))

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"x{i}", 2026, 4, 1 + i, 12) for i in range(10)]
        policy = RetentionPolicy(daily=3, weekly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


class TestProtection(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"x{i}", 2026, 4, 1, i) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"x4", "x3"})
        self.assertEqual(plan.protected, frozenset({"x4", "x3"}))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("old", 2026, 1, 1), art("new", 2026, 1, 2)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = [
            art("ancient-release", 2020, 1, 1, pinned=True),
            art("old", 2026, 1, 1),
            art("new", 2026, 1, 2),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"ancient-release"})
        self.assertEqual(plan.reasons["ancient-release"], ("pinned",))

    def test_pinned_kept_outside_bucket_selection(self) -> None:
        artifacts = [
            art("pinned-old", 2026, 1, 1, pinned=True),
            art("d2", 2026, 1, 2),
            art("d3", 2026, 1, 3),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"pinned-old", "d2", "d3"})

    def test_floor_larger_than_inventory(self) -> None:
        artifacts = [art("a", 2026, 1, 1), art("b", 2026, 1, 2)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset(), reasons={})
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("latest", 2026, 1, 1)
        bad = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"}), reasons={})
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_verify_plan_rejects_overlap(self) -> None:
        a = art("a", 2026, 1, 1)
        bad = RetentionPlan(keep=(a,), prune=(a,), protected=frozenset(), reasons={})
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:03d}", start + timedelta(hours=5 * i), 10, pinned=i % 17 == 0) for i in range(300)
        ]
        for keep_latest in (0, 1, 5):
            plan = plan_retention(artifacts, RetentionPolicy(daily=2, weekly=1, keep_latest=keep_latest))
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("a", 2026, 1, 1, size=1_000),
            art("b", 2026, 1, 2, size=2_500, pinned=True),
            art("c", 2026, 1, 3, size=4_000),
            art("d", 2026, 1, 4, size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"a", "c"})
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([], RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1, size=-5)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
