import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_210 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *ts: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*ts, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestGfsTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2024, 5, 1, 10, 5),
            art("b", 2024, 5, 1, 10, 50),
            art("c", 2024, 5, 1, 11, 0),
            art("d", 2024, 5, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_daily_weekly_monthly_counts(self) -> None:
        start = datetime(2024, 1, 1, 12, tzinfo=UTC)
        artifacts = [Artifact(f"build-{i:03d}", start + timedelta(days=i), 10) for i in range(120)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=7, weekly=4, monthly=3, keep_latest=0))
        reasons = plan.reasons
        self.assertEqual(sum("daily" in r for r in reasons.values()), 7)
        self.assertEqual(sum("weekly" in r for r in reasons.values()), 4)
        self.assertEqual(sum("monthly" in r for r in reasons.values()), 3)
        # The newest day (Mon 2024-04-29) also opens the newest ISO week and month.
        self.assertEqual(reasons["build-119"], ("daily", "weekly", "monthly"))
        self.assertEqual(reasons["build-090"], ("monthly",))  # 2024-03-31
        self.assertEqual(len(plan.keep) + len(plan.prune), 120)

    def test_tiers_count_buckets_with_artifacts_not_calendar_slots(self) -> None:
        artifacts = [art("old", 2023, 1, 15), art("new", 2024, 6, 15)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old"])

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"x{i}", 2024, 3, 1 + i % 28, i % 24) for i in range(40)]
        policy = RetentionPolicy(hourly=5, daily=3, weekly=2, monthly=1)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(artifacts[::-1], policy))


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        artifacts = [art("late", 2024, 5, 1, 23, 59, 59), art("early", 2024, 5, 2, 0, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])

    def test_iso_week_starts_monday(self) -> None:
        artifacts = [
            art("sat", 2024, 5, 4, 12),
            art("sun", 2024, 5, 5, 23),
            art("mon", 2024, 5, 6, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spans_new_year(self) -> None:
        # 2024-12-30 and 2025-01-01 both fall in ISO week 2025-W01.
        artifacts = [art("dec30", 2024, 12, 30), art("jan01", 2025, 1, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan01"])

    def test_month_boundary(self) -> None:
        artifacts = [art("feb", 2024, 2, 29, 23, 59), art("mar", 2024, 3, 1, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2024-01-01 01:00+02:00 is 2023-12-31 23:00 UTC, i.e. still December.
        artifacts = [
            art("local-jan", 2024, 1, 1, 1, tz=plus_two),
            art("utc-dec", 2023, 12, 31, 12),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local-jan"])
        self.assertEqual(names(plan.prune), ["utc-dec"])

    def test_same_instant_in_different_zones_shares_hour(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [art("ny", 2024, 5, 1, 5, 30, tz=minus_five), art("utc", 2024, 5, 1, 10, 45)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["utc"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2024, 1, 1), 1)


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art("a", 2024, 1, 1, size=1000),
            art("b", 2024, 1, 2, size=2000, pinned=True),
            art("c", 2024, 1, 3, size=3000),
            art("d", 2024, 1, 4, size=4000),
        ]

    def test_zero_counts_still_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["d", "b"])
        self.assertEqual(plan.reasons, {"d": ("latest",), "b": ("pinned",)})
        self.assertEqual(plan.protected, frozenset({"b", "d"}))

    def test_pinned_overrides_tier_pruning(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d", "b"])
        self.assertNotIn("b", names(plan.prune))

    def test_latest_floor_larger_than_tiers(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=1, keep_latest=3))
        self.assertEqual(names(plan.keep), ["d", "c", "b"])
        self.assertEqual(plan.reasons["d"], ("latest", "daily"))

    def test_floor_exceeding_artifact_count_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_rejects_protected_in_prune(self) -> None:
        pinned = self.artifacts[1]
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        floor = self.artifacts[3]
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"d"})))

    def test_no_plan_ever_prunes_protected(self) -> None:
        start = datetime(2024, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"n{i}", start + timedelta(hours=7 * i), i, pinned=i % 11 == 0) for i in range(200)
        ]
        for counts in [(0, 0, 0, 0, 0), (3, 2, 1, 1, 2), (24, 7, 4, 12, 5)]:
            policy = RetentionPolicy(*counts)
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            newest = sorted(artifacts, key=lambda a: a.created_at, reverse=True)[: policy.keep_latest]
            self.assertFalse(pruned & set(names(tuple(newest))))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_and_retained_bytes(self) -> None:
        artifacts = [
            art("a", 2024, 1, 1, size=1000),
            art("b", 2024, 1, 2, size=2000, pinned=True),
            art("c", 2024, 1, 3, size=3000),
            art("d", 2024, 1, 4, size=4000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 4000)
        self.assertEqual(plan.retained_bytes, 6000)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=5))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        for tier in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            with self.assertRaises(ValueError):
                replace(RetentionPolicy(), **{tier: -1})

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("bad", 2024, 1, 1, size=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", 2024, 1, 1), art("x", 2024, 1, 2)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
