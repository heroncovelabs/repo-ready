import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_358 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def artifact(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            artifact("a", datetime(2026, 1, 1, 12))

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            artifact("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([artifact("a", ts), artifact("a", ts)], RetentionPolicy())


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 3, 1, 10, tzinfo=UTC)
        items = [
            artifact("h10a", base),
            artifact("h10b", base + timedelta(minutes=59, seconds=59)),
            artifact("h11", base + timedelta(hours=1)),
            artifact("h12", base + timedelta(hours=2, minutes=30)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h12", "h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a"])

    def test_daily_boundary_at_utc_midnight(self) -> None:
        items = [
            artifact("late", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC)),
            artifact("early", datetime(2026, 3, 2, 0, 0, 0, tzinfo=UTC)),
            artifact("older", datetime(2026, 2, 28, 12, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])
        self.assertEqual(names(plan.prune), ["older"])

    def test_weekly_boundary_between_sunday_and_monday(self) -> None:
        # 2026-03-01 is a Sunday, 2026-03-02 a Monday (ISO weeks 9 and 10).
        items = [
            artifact("mon", datetime(2026, 3, 2, 0, 0, tzinfo=UTC)),
            artifact("sun", datetime(2026, 3, 1, 23, 59, tzinfo=UTC)),
            artifact("sat", datetime(2026, 2, 28, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(plan.reasons["sun"], ("weekly",))
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_boundary(self) -> None:
        items = [
            artifact("feb", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            artifact("jan_end", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            artifact("jan_mid", datetime(2026, 1, 15, tzinfo=UTC)),
            artifact("dec", datetime(2025, 12, 31, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb", "jan_end"])
        self.assertEqual(names(plan.prune), ["jan_mid", "dec"])

    def test_empty_buckets_do_not_consume_count(self) -> None:
        items = [
            artifact("d10", datetime(2026, 3, 10, tzinfo=UTC)),
            artifact("d5", datetime(2026, 3, 5, tzinfo=UTC)),
            artifact("d1", datetime(2026, 3, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d10", "d5"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        base = datetime(2026, 3, 31, 12, tzinfo=UTC)
        items = [artifact(f"d{i}", base - timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(items, policy)
        # Daily: d0..d2. Weekly: d0 (Tue 31 Mar), d2 (Sun 29 Mar).
        # Monthly: d0 (Mar), d31 (Feb 28), d59 (Jan 31).
        self.assertEqual(names(plan.keep), ["d0", "d1", "d2", "d31", "d59"])
        self.assertEqual(plan.reasons["d0"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d2"], ("daily", "weekly"))
        self.assertEqual(plan.reasons["d31"], ("monthly",))
        self.assertEqual(len(plan.prune), 55)

    def test_input_order_does_not_matter(self) -> None:
        base = datetime(2026, 3, 1, tzinfo=UTC)
        items = [artifact(f"a{i}", base + timedelta(hours=i)) for i in range(5)]
        policy = RetentionPolicy(hourly=2)
        self.assertEqual(plan_retention(items, policy), plan_retention(reversed(items), policy))


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        items = [
            artifact("offset", datetime(2026, 3, 2, 1, 30, tzinfo=plus_two)),
            artifact("utc", datetime(2026, 3, 1, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["offset"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_same_instant_in_different_zones_ranked_by_name(self) -> None:
        instant = datetime(2026, 3, 1, 12, tzinfo=UTC)
        items = [
            artifact("a", instant),
            artifact("b", instant.astimezone(timezone(timedelta(hours=-5)))),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 3, 1, tzinfo=UTC)
        self.items = [
            artifact(f"a{i}", base + timedelta(days=i), pinned=(i == 0)) for i in range(5)
        ]

    def test_zero_counts_keep_pinned_and_latest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3", "a0"])
        self.assertEqual(names(plan.prune), ["a2", "a1"])
        self.assertEqual(plan.protected, frozenset({"a0", "a3", "a4"}))
        self.assertEqual(plan.reasons["a0"], ("pinned",))
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a4", "a0"])

    def test_pinned_overrides_tier_pruning(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a4", "a0"])
        self.assertNotIn("a0", names(plan.prune))

    def test_pinned_and_tier_reasons_accumulate(self) -> None:
        items = [artifact("only", datetime(2026, 3, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(items, RetentionPolicy(daily=1))
        self.assertEqual(plan.reasons["only"], ("pinned", "latest", "daily"))

    def test_keep_latest_larger_than_input_keeps_everything(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = self.items[0]
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(prune=(pinned,)))

    def test_verify_rejects_pruned_protected_artifact(self) -> None:
        latest = self.items[4]
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(prune=(latest,), protected=frozenset({"a4"})))

    def test_verify_rejects_overlapping_sets(self) -> None:
        item = self.items[2]
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(item,), prune=(item,)))

    def test_generated_plans_never_prune_protected(self) -> None:
        for keep_latest in range(4):
            for daily in range(3):
                plan = plan_retention(
                    self.items, RetentionPolicy(daily=daily, keep_latest=keep_latest)
                )
                pruned = set(names(plan.prune))
                self.assertFalse(pruned & plan.protected)
                self.assertFalse(any(a.pinned for a in plan.prune))
                self.assertEqual(len(plan.keep) + len(plan.prune), len(self.items))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        base = datetime(2026, 3, 1, tzinfo=UTC)
        items = [
            artifact("new", base + timedelta(days=3), size=1_000),
            artifact("pin", base + timedelta(days=2), size=5_000, pinned=True),
            artifact("old1", base + timedelta(days=1), size=250),
            artifact("old2", base, size=750),
        ]
        plan = plan_retention(items, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["old1", "old2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=7))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
