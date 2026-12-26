import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_028 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


def hourly_series(count: int, start: datetime) -> list[Artifact]:
    return [art(f"b{i}", start + timedelta(hours=i)) for i in range(count)]


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        start = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
        artifacts = [
            art("h10a", start),
            art("h10b", start + timedelta(minutes=30)),
            art("h11a", start + timedelta(hours=1, minutes=5)),
            art("h11b", start + timedelta(hours=1, minutes=50)),
            art("h12", start + timedelta(hours=2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h12", "h11b"])
        self.assertEqual(names(plan.prune), ["h11a", "h10b", "h10a"])

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 3, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after"])

    def test_weekly_boundary_follows_iso_weeks(self) -> None:
        # 2026-03-08 is a Sunday, 2026-03-09 a Monday starting a new ISO week.
        artifacts = [
            art("mon_prev", datetime(2026, 3, 2, 12, tzinfo=UTC)),
            art("sun", datetime(2026, 3, 8, 23, tzinfo=UTC)),
            art("mon", datetime(2026, 3, 9, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["mon_prev"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan_early", datetime(2026, 1, 2, tzinfo=UTC)),
            art("jan_end", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("mar", datetime(2026, 3, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb", "jan_end"])
        self.assertEqual(names(plan.prune), ["jan_early"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        artifacts = hourly_series(72, datetime(2026, 3, 1, 0, tzinfo=UTC))
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b71", "b70", "b69", "b47", "b23"])
        self.assertEqual(plan.reasons["b71"], ("hourly", "daily"))
        self.assertEqual(plan.reasons["b47"], ("daily",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 72)

    def test_zero_counts_with_zero_floor_prunes_everything(self) -> None:
        artifacts = hourly_series(4, datetime(2026, 3, 1, tzinfo=UTC))
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 4)


class TestTimezones(unittest.TestCase):
    def test_offset_timestamps_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30+02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("utc_prev_day", datetime(2026, 3, 1, 22, 0, tzinfo=UTC)),
            art("local_next_day", datetime(2026, 3, 2, 1, 30, tzinfo=plus_two)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local_next_day"])
        self.assertEqual(names(plan.prune), ["utc_prev_day"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("later", datetime(2026, 3, 1, 9, 0, tzinfo=minus_five)),  # 14:00 UTC
            art("earlier", datetime(2026, 3, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["later"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 3, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = hourly_series(5, start) + [art("release", start - timedelta(days=365), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertIn("release", plan.protected)

    def test_pinned_overrides_tier_selection(self) -> None:
        start = datetime(2026, 3, 1, 10, tzinfo=UTC)
        artifacts = [
            art("old_in_hour", start, pinned=True),
            art("new_in_hour", start + timedelta(minutes=40)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new_in_hour", "old_in_hour"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_kept_with_zero_counts(self) -> None:
        artifacts = hourly_series(6, datetime(2026, 3, 1, tzinfo=UTC))
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b5", "b4"])
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = hourly_series(3, datetime(2026, 3, 1, tzinfo=UTC))
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b2"])

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2025, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"a{i}", start + timedelta(hours=7 * i), pinned=i % 11 == 0) for i in range(300)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(hourly=5, daily=3, weekly=2, monthly=1, keep_latest=3),
            RetentionPolicy(monthly=12, keep_latest=10),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(len(pruned) + len(plan.keep), len(artifacts))

    def test_verify_plan_rejects_pinned_in_prune(self) -> None:
        pinned = art("p", datetime(2026, 3, 1, tzinfo=UTC), pinned=True)
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        artifact = art("x", datetime(2026, 3, 1, tzinfo=UTC))
        with self.assertRaises(AssertionError):
            verify_plan(RetentionPlan(keep=(), prune=(artifact,), protected=frozenset({"x"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 3, 1, tzinfo=UTC)
        artifacts = [
            art("a", start, size=1_000),
            art("b", start + timedelta(hours=1), size=2_500, pinned=True),
            art("c", start + timedelta(hours=2), size=4_000),
            art("d", start + timedelta(hours=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c", "a"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = hourly_series(3, datetime(2026, 3, 1, tzinfo=UTC))
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_non_int_count_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetentionPolicy(hourly=True)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 3, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts + timedelta(hours=1))], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2026, 3, 1, tzinfo=UTC), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
