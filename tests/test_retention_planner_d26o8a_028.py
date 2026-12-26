import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_028 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts):
    return [a.name for a in artifacts]


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            art("h12a", base + timedelta(minutes=5)),
            art("h12b", base + timedelta(minutes=50)),
            art("h11", base - timedelta(minutes=30)),
            art("h10", base - timedelta(minutes=90)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h12b", "h11"])
        self.assertEqual(names(plan.prune), ["h12a", "h10"])
        self.assertEqual(plan.reasons["h11"], ("hourly",))

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 3, 9, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 3, 10, 0, 0, 0, tzinfo=UTC)),
            art("earlier", datetime(2026, 3, 9, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["earlier"])

    def test_weekly_bucket_boundary_sunday_to_monday(self) -> None:
        # 2026-03-08 is a Sunday, 2026-03-09 a Monday (new ISO week).
        artifacts = [
            art("mon", datetime(2026, 3, 9, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2026, 3, 8, 23, 59, tzinfo=UTC)),
            art("sat", datetime(2026, 3, 7, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            art("apr", datetime(2026, 4, 1, 0, 0, tzinfo=UTC)),
            art("mar_end", datetime(2026, 3, 31, 23, 59, tzinfo=UTC)),
            art("mar_mid", datetime(2026, 3, 15, tzinfo=UTC)),
            art("feb", datetime(2026, 2, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["apr", "mar_end"])
        self.assertEqual(names(plan.prune), ["mar_mid", "feb"])

    def test_tiers_combine_and_record_all_reasons(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [art(f"a{i}", base - timedelta(days=i)) for i in range(40)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["a0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertIn("a1", names(plan.keep))
        self.assertIn("a2", names(plan.keep))
        # Previous ISO week ends Sunday 2026-03-08 (a2); previous month ends 2026-02-28 (a10).
        self.assertIn("weekly", plan.reasons["a2"])
        self.assertEqual(plan.reasons["a10"], ("monthly",))
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("local", datetime(2026, 3, 10, 1, 30, tzinfo=plus_two)),
            art("utc", datetime(2026, 3, 9, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 3, 10, 12))], RetentionPolicy())


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        self.artifacts = [
            art("new", base, size=10),
            art("mid", base - timedelta(days=1), size=20, pinned=True),
            art("old", base - timedelta(days=2), size=30),
            art("oldest", base - timedelta(days=3), size=40),
        ]

    def test_zero_counts_still_keep_pinned_and_latest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["new", "mid"])
        self.assertEqual(plan.reasons["new"], ("latest",))
        self.assertEqual(plan.reasons["mid"], ("pinned",))
        self.assertEqual(plan.protected, frozenset({"new", "mid"}))

    def test_safety_floor_keeps_latest_n(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), ["new", "mid", "old"])
        self.assertEqual(names(plan.prune), ["oldest"])

    def test_pinned_overrides_pruning_outside_tiers(self) -> None:
        pinned_old = art("ancient", datetime(2020, 1, 1, tzinfo=UTC), size=999, pinned=True)
        plan = plan_retention(
            self.artifacts + [pinned_old], RetentionPolicy(daily=1, keep_latest=0)
        )
        self.assertIn("ancient", names(plan.keep))
        self.assertNotIn("ancient", names(plan.prune))
        for artifact in plan.prune:
            self.assertFalse(artifact.pinned)

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        pinned = self.artifacts[1]
        bad = RetentionPlan(keep=(), prune=(pinned,))
        with self.assertRaises(ValueError):
            verify_plan(bad)
        floor = self.artifacts[0]
        bad = RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"new"}))
        with self.assertRaises(ValueError):
            verify_plan(bad)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            art("a", base, size=1_000),
            art("b", base - timedelta(days=1), size=2_500),
            art("c", base - timedelta(days=2), size=4_000, pinned=True),
            art("d", base - timedelta(days=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["b", "d"])
        self.assertEqual(plan.reclaimed_bytes, 10_500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        plan = plan_retention([art("a", base, size=5)], RetentionPolicy())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 3, 10, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        ts = datetime(2026, 3, 10, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
