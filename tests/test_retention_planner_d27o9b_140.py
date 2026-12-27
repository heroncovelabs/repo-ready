import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_140 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def artifact(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact(name="a", created_at=datetime(2026, 1, 1), size_bytes=1)

    def test_offsets_are_normalised_to_utc_buckets(self) -> None:
        # 2026-03-02 01:30+02:00 is 2026-03-01 23:30 UTC: same UTC day as "b".
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            artifact("a", at(2026, 3, 2, 1, 30, tz=plus_two)),
            artifact("b", at(2026, 3, 1, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_newest_ordering_uses_instants_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # "a" reads 20:00 but is 2026-03-02 01:00 UTC, newer than "b".
        artifacts = [
            artifact("b", at(2026, 3, 2, 0, 0)),
            artifact("a", at(2026, 3, 1, 20, 0, tz=minus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["a"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            artifact("h10-end", at(2026, 5, 1, 10, 59, 59)),
            artifact("h10-start", at(2026, 5, 1, 10, 0, 0)),
            artifact("h09-end", at(2026, 5, 1, 9, 59, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h10-end", "h09-end"])
        self.assertEqual(names(plan.prune), ["h10-start"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            artifact("d2-midnight", at(2026, 5, 2, 0, 0, 0)),
            artifact("d1-late", at(2026, 5, 1, 23, 59, 59)),
            artifact("d1-early", at(2026, 5, 1, 0, 0, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2-midnight", "d1-late"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-05-04 is a Monday; 2026-05-03 is the Sunday before.
        artifacts = [
            artifact("mon", at(2026, 5, 4, 0, 0)),
            artifact("sun", at(2026, 5, 3, 23, 59)),
            artifact("sat", at(2026, 5, 2, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_weekly_bucket_spans_iso_year_boundary(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) are both in ISO week 2026-W53.
        artifacts = [
            artifact("jan1", at(2027, 1, 1, 8, 0)),
            artifact("dec31", at(2026, 12, 31, 8, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            artifact("mar1", at(2026, 3, 1, 0, 0)),
            artifact("feb28", at(2026, 2, 28, 23, 59)),
            artifact("feb1", at(2026, 2, 1, 0, 0)),
            artifact("jan15", at(2026, 1, 15, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar1", "feb28"])
        self.assertEqual(names(plan.prune), ["feb1", "jan15"])


class TestGfsCombination(unittest.TestCase):
    def test_tiers_combine_and_reasons_are_recorded(self) -> None:
        start = at(2026, 1, 1, 0, 0)
        artifacts = [artifact(f"b{i:03d}", start + timedelta(hours=6 * i)) for i in range(4 * 90)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=3, keep_latest=1)
        plan = plan_retention(artifacts, policy)

        newest = artifacts[-1].name
        self.assertEqual(plan.reasons[newest], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))
        self.assertEqual(sum("hourly" in r for r in plan.reasons.values()), 2)
        self.assertEqual(sum("daily" in r for r in plan.reasons.values()), 3)
        self.assertEqual(sum("weekly" in r for r in plan.reasons.values()), 2)
        self.assertEqual(sum("monthly" in r for r in plan.reasons.values()), 3)
        self.assertLess(len(plan.keep), 2 + 3 + 2 + 3 + 1)

    def test_input_order_does_not_matter(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [artifact(f"b{i}", start + timedelta(hours=5 * i)) for i in range(50)]
        policy = RetentionPolicy(hourly=3, daily=4, weekly=2, monthly=1)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(reversed(artifacts), policy))

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([artifact("a", at(2026, 1, 1)), artifact("a", at(2026, 1, 2))], RetentionPolicy())

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=5))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = at(2025, 1, 1)
        self.artifacts = [artifact(f"b{i:02d}", start + timedelta(days=10 * i)) for i in range(20)]

    def test_zero_counts_keep_only_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), ["b19", "b18", "b17"])
        self.assertEqual(plan.protected, frozenset({"b19", "b18", "b17"}))

    def test_default_floor_keeps_newest_even_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b19"])

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[0] = artifact("b00", artifacts[0].created_at, pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b00"])
        self.assertEqual(plan.reasons["b00"], ("pinned",))
        self.assertNotIn("b00", names(plan.prune))

    def test_pinned_override_inside_competing_bucket(self) -> None:
        # Both artifacts share a day; the older one loses the daily slot but is pinned.
        artifacts = [
            artifact("new", at(2026, 6, 1, 18, 0)),
            artifact("old", at(2026, 6, 1, 6, 0), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old"])
        self.assertEqual(plan.prune, ())

    def test_floor_larger_than_input_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=100))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = artifact("p", at(2026, 1, 1), pinned=True)
        with self.assertRaisesRegex(ValueError, "pinned"):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = artifact("l", at(2026, 1, 1))
        with self.assertRaisesRegex(ValueError, "protected"):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"})))

    def test_verify_plan_rejects_kept_and_pruned_artifact(self) -> None:
        a = artifact("a", at(2026, 1, 1))
        with self.assertRaisesRegex(ValueError, "both"):
            verify_plan(RetentionPlan(keep=(a,), prune=(a,)))

    def test_generated_plans_never_prune_protected(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            artifact(f"b{i:03d}", start + timedelta(hours=7 * i), pinned=i % 13 == 0) for i in range(200)
        ]
        for keep_latest in (0, 1, 5):
            for count in (0, 1, 4):
                policy = RetentionPolicy(count, count, count, count, keep_latest)
                plan = plan_retention(artifacts, policy)
                pruned = set(names(plan.prune))
                self.assertFalse(pruned & plan.protected)
                self.assertFalse(any(a.pinned for a in plan.prune))
                expected = {a.name for a in artifacts if a.pinned}
                expected |= {a.name for a in artifacts[len(artifacts) - keep_latest :]}
                self.assertEqual(plan.protected, expected)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            artifact("a", at(2026, 4, 3), size=1_000),
            artifact("b", at(2026, 4, 2), size=2_500, pinned=True),
            artifact("c", at(2026, 4, 1), size=4_000),
            artifact("d", at(2026, 3, 31), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c", "d"])
        self.assertEqual(plan.reclaimed_bytes, 12_000)
        self.assertEqual(plan.kept_bytes, 3_500)

    def test_zero_size_artifacts_reclaim_nothing(self) -> None:
        artifacts = [artifact("a", at(2026, 4, 2), size=0), artifact("b", at(2026, 4, 1), size=0)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.prune), ["b"])
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            artifact("a", at(2026, 4, 1), size=-1)


if __name__ == "__main__":
    unittest.main()
