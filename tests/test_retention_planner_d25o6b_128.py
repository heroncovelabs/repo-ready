import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_128 import (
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


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("naive", datetime(2026, 1, 1, 12))

    def test_offset_timestamps_are_bucketed_in_utc(self) -> None:
        # 01:30 at +05:00 is 20:30 UTC on the previous day.
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("early", at(2026, 1, 1, 8)),
            art("offset", at(2026, 1, 2, 1, 30, tz=plus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["offset"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("utc-noon", at(2026, 3, 1, 12)),
            art("pst-five", at(2026, 3, 1, 5, tz=minus_eight)),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["pst-five"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary_splits_buckets(self) -> None:
        artifacts = [
            art("a", at(2026, 5, 1, 10, 0, 0)),
            art("b", at(2026, 5, 1, 10, 59, 59)),
            art("c", at(2026, 5, 1, 11, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_day_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", at(2026, 5, 1, 23, 59, 59)),
            art("after", at(2026, 5, 2, 0, 0, 0)),
            art("later", at(2026, 5, 2, 18)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["later", "before"])
        self.assertEqual(names(plan.prune), ["after"])

    def test_iso_week_starts_on_monday(self) -> None:
        artifacts = [
            art("sunday", at(2026, 5, 3, 23)),
            art("monday", at(2026, 5, 4, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])

    def test_iso_week_spans_year_end(self) -> None:
        # 2026-12-29 and 2027-01-01 both fall in ISO week 2026-W53.
        artifacts = [
            art("dec", at(2026, 12, 29)),
            art("jan", at(2027, 1, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan"])
        self.assertEqual(names(plan.prune), ["dec"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jan-first", at(2026, 1, 1)),
            art("jan-last", at(2026, 1, 31, 23, 59)),
            art("feb", at(2026, 2, 1)),
            art("dec", at(2025, 12, 31, 23, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb", "jan-last"])
        self.assertEqual(names(plan.prune), ["jan-first", "dec"])

    def test_count_limits_buckets_not_artifacts(self) -> None:
        start = at(2026, 6, 1)
        artifacts = [art(f"d{day}", start + timedelta(days=day)) for day in range(10)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d9", "d8", "d7"])
        self.assertEqual(len(plan.prune), 7)

    def test_combined_policy_reasons(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [art(f"d{day:03d}", start + timedelta(days=day)) for day in range(90)]
        plan = plan_retention(
            artifacts, RetentionPolicy(daily=7, weekly=4, monthly=3, keep_latest=1)
        )
        # Last day is 2026-03-31 (d089).
        self.assertEqual(plan.reasons["d089"], ("latest", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d058"], ("monthly",))  # 2026-02-28
        self.assertEqual(plan.reasons["d030"], ("monthly",))  # 2026-01-31
        self.assertEqual(plan.reasons["d087"], ("daily", "weekly"))  # Sunday 2026-03-29
        self.assertEqual(plan.reasons["d080"], ("weekly",))  # Sunday 2026-03-22
        # 7 daily, 2 extra weekly (Mar 22, Mar 15), 2 extra monthly (Feb 28, Jan 31).
        self.assertEqual(len(plan.keep), 7 + 2 + 2)
        self.assertEqual(len(plan.keep) + len(plan.prune), 90)

    def test_input_order_does_not_matter(self) -> None:
        start = at(2026, 6, 1)
        artifacts = [art(f"h{hour:02d}", start + timedelta(hours=hour)) for hour in range(48)]
        policy = RetentionPolicy(hourly=5, daily=2, keep_latest=1)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(artifacts[::-1], policy))


class TestSafetyRules(unittest.TestCase):
    def setUp(self) -> None:
        start = at(2026, 1, 1)
        self.artifacts = [art(f"b{i}", start + timedelta(days=i)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))

    def test_zero_everything_prunes_all_unpinned(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 5)

    def test_pinned_override_with_zero_counts(self) -> None:
        self.artifacts[0] = art("b0", self.artifacts[0].created_at, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b0"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertIn("b0", plan.protected)

    def test_pinned_kept_even_outside_buckets(self) -> None:
        old = art("ancient", at(2020, 1, 1), pinned=True)
        plan = plan_retention([*self.artifacts, old], RetentionPolicy(daily=1, keep_latest=1))
        self.assertIn("ancient", names(plan.keep))
        self.assertNotIn("ancient", names(plan.prune))

    def test_floor_larger_than_inventory_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=50))
        self.assertEqual(len(plan.keep), 5)
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("pinned", at(2026, 1, 1), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(ValueError):
            verify_plan(bad)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("latest", at(2026, 1, 1))
        bad = RetentionPlan(keep=(), prune=(latest,), reasons={}, protected=frozenset({"latest"}))
        with self.assertRaisesRegex(ValueError, "latest"):
            verify_plan(bad)

    def test_generated_plans_never_prune_protected(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            art(f"x{i:03d}", start + timedelta(hours=7 * i), pinned=i % 11 == 0) for i in range(200)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=4),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(artifact.pinned for artifact in plan.prune))


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [
            art("new", at(2026, 4, 3), size=1_000),
            art("mid", at(2026, 4, 2), size=2_500),
            art("old", at(2026, 4, 1), size=4_000, pinned=True),
            art("older", at(2026, 3, 31), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "older"])
        self.assertEqual(plan.reclaimed_bytes, 3_250)
        self.assertEqual(plan.retained_bytes, 5_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", at(2026, 4, 1), size=999)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.retained_bytes, 999)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("neg", at(2026, 1, 1), size=-5)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("dup", at(2026, 1, 1)), art("dup", at(2026, 1, 2))]
        with self.assertRaisesRegex(ValueError, "dup"):
            plan_retention(artifacts, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
