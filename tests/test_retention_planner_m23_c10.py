import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_c10 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, *when: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 1, 1, 12), 10)

    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        late = art("late", 2026, 3, 11, 1, 30, tz=plus_two)
        early = art("early", 2026, 3, 10, 22, 0)
        self.assertEqual(late.created_at_utc, datetime(2026, 3, 10, 23, 30, tzinfo=UTC))
        plan = plan_retention([late, early], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_ordering_uses_instants_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 20:00 at -05:00 is 01:00 UTC next day, newer than 23:00 UTC.
        a = art("a", 2026, 3, 10, 20, 0, tz=minus_five)
        b = art("b", 2026, 3, 10, 23, 0)
        plan = plan_retention([b, a], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["a"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10-59", 2026, 5, 1, 10, 59, 59),
            art("h11-00", 2026, 5, 1, 11, 0, 0),
            art("h11-30", 2026, 5, 1, 11, 30),
            art("h09-00", 2026, 5, 1, 9, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-30", "h10-59"])
        self.assertEqual(names(plan.prune), ["h11-00", "h09-00"])

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", 2026, 5, 1, 23, 59, 59),
            art("after", 2026, 5, 2, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("mon", 2026, 6, 1, 0, 0),  # Monday, ISO week 23
            art("sun", 2026, 5, 31, 23, 0),  # Sunday, ISO week 22
            art("sat", 2026, 5, 30, 12, 0),  # Saturday, ISO week 22
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_weekly_spans_year_end(self) -> None:
        # 2025-12-29 and 2026-01-01 share ISO week 1 of 2026.
        artifacts = [art("jan1", 2026, 1, 1), art("dec29", 2025, 12, 29)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("mar1", 2026, 3, 1, 0, 0),
            art("feb28", 2026, 2, 28, 23, 59),
            art("feb1", 2026, 2, 1),
            art("jan15", 2026, 1, 15),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar1", "feb28"])
        self.assertEqual(names(plan.prune), ["feb1", "jan15"])

    def test_counts_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 4, 30, 18, tzinfo=UTC)
        artifacts = [Artifact(f"b{i}", start - timedelta(hours=6 * i), 10) for i in range(40)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b1"], ("hourly",))
        self.assertEqual(plan.reasons["b4"], ("daily",))
        self.assertEqual(plan.reasons["b8"], ("daily",))
        # 2026-04-30 is a Thursday; the previous ISO week ends Sunday 04-26 18:00.
        self.assertEqual(plan.reasons["b16"], ("weekly",))
        # The previous month (2026-03-31) is older than the oldest artifact.
        self.assertEqual(names(plan.keep), ["b0", "b1", "b4", "b8", "b16"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertTrue(set(names(plan.keep)).isdisjoint(names(plan.prune)))

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestSafetyRules(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [art(f"d{day}", 2026, 7, day, size=day * 10) for day in range(1, 11)]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), ["d10", "d9", "d8"])
        self.assertEqual(plan.protected, {"d10", "d9", "d8"})

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["d10"])

    def test_pinned_override_survives_zero_counts(self) -> None:
        artifacts = [*self.artifacts, art("release", 2020, 1, 1, size=999, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertNotIn("release", names(plan.prune))

    def test_pinned_outside_buckets_is_kept(self) -> None:
        artifacts = [*self.artifacts, art("old-pin", 2026, 7, 1, 6, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d10", "d9", "old-pin"])
        for artifact in plan.prune:
            self.assertFalse(artifact.pinned)

    def test_plan_rejects_pruning_protected_artifact(self) -> None:
        pinned = art("pinned", 2026, 1, 1, pinned=True)
        with self.assertRaises(ValueError):
            RetentionPlan(keep=(), prune=(pinned,), reasons={})
        latest = art("latest", 2026, 1, 2)
        with self.assertRaises(ValueError):
            RetentionPlan(keep=(), prune=(latest,), reasons={"latest": ("latest",)})

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", 2026, 1, 1), art("x", 2026, 1, 2)], RetentionPolicy())


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [art(f"d{day}", 2026, 7, day, size=day * 10) for day in range(1, 6)]
        artifacts.append(art("pin", 2026, 6, 1, size=1000, pinned=True))
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(names(plan.prune), ["d4", "d3", "d2", "d1"])
        self.assertEqual(plan.reclaimed_bytes, 40 + 30 + 20 + 10)
        self.assertEqual(plan.retained_bytes, 50 + 1000)

    def test_nothing_to_reclaim_when_everything_kept(self) -> None:
        artifacts = [art("a", 2026, 1, 1, size=5), art("b", 2026, 2, 1, size=7)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=12))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("bad", 2026, 1, 1, size=-1)


if __name__ == "__main__":
    unittest.main()
