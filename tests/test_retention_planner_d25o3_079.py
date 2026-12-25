import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_079 import Artifact, RetentionPolicy, plan_retention

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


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
        self.assertEqual(names(plan.keep), {"h12b", "h11"})
        self.assertEqual(names(plan.prune), {"h12a", "h10"})
        self.assertEqual(plan.reasons["h12b"], ("hourly",))

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 3, 9, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 3, 10, 0, 0, 0, tzinfo=UTC)),
            art("older", datetime(2026, 3, 9, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"after", "before"})
        self.assertEqual(names(plan.prune), {"older"})

    def test_weekly_bucket_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("sunday", datetime(2026, 3, 8, 23, 0, tzinfo=UTC)),
            art("monday", datetime(2026, 3, 9, 0, 0, tzinfo=UTC)),
            art("saturday", datetime(2026, 3, 7, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"monday", "sunday"})
        self.assertEqual(names(plan.prune), {"saturday"})

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            art("jan-end", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb-start", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan-mid", datetime(2026, 1, 15, tzinfo=UTC)),
            art("dec", datetime(2025, 12, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-start", "jan-end"})
        self.assertEqual(names(plan.prune), {"jan-mid", "dec"})

    def test_tiers_combine_and_record_all_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [art(f"d{i:02d}", start + timedelta(days=i)) for i in range(60)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0))
        self.assertEqual(plan.reasons["d59"], ("hourly", "daily", "weekly", "monthly"))
        # d59 is Sunday 2026-03-01: the previous ISO week ends on d52, the previous month on d58.
        self.assertEqual(names(plan.keep), {"d59", "d58", "d57", "d52"})
        self.assertEqual(plan.reasons["d58"], ("daily", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 01:30 at +02:00 is 23:30 UTC on the previous day.
            art("local-early", datetime(2026, 3, 10, 1, 30, tzinfo=plus_two)),
            art("utc-late", datetime(2026, 3, 9, 22, 0, tzinfo=UTC)),
            art("utc-next", datetime(2026, 3, 10, 0, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"utc-next", "local-early"})
        self.assertEqual(names(plan.prune), {"utc-late"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 3, 10, 12, 0))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 5, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", start + timedelta(hours=i), size=10 * (i + 1)) for i in range(6)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b5", "b4"})
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))
        self.assertEqual(plan.reasons["b5"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b5"})

    def test_pinned_override_with_zero_counts(self) -> None:
        self.artifacts[0] = art("b0", self.artifacts[0].created_at, size=10, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"b0"})
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertNotIn("b0", names(plan.prune))

    def test_pinned_artifact_outside_tier_window_is_kept(self) -> None:
        old = art("ancient", datetime(2020, 1, 1, tzinfo=UTC), size=999, pinned=True)
        plan = plan_retention([*self.artifacts, old], RetentionPolicy(hourly=1, keep_latest=1))
        self.assertIn("ancient", names(plan.keep))
        self.assertIn("ancient", plan.protected)
        self.assertTrue(all(not a.pinned for a in plan.prune))
        self.assertTrue(all(a.name not in plan.protected for a in plan.prune))

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts, size=-1)], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [
            art("a", start, size=1_000),
            art("b", start + timedelta(hours=1), size=2_500, pinned=True),
            art("c", start + timedelta(hours=2), size=4_000),
            art("d", start + timedelta(hours=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"a", "c"})
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        start = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [art(f"x{i}", start + timedelta(hours=i), size=50) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
