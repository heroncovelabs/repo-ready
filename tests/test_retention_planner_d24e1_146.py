import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_146 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
        artifacts = [
            art("h10a", base),
            art("h10b", base + timedelta(minutes=59, seconds=59)),
            art("h11", base + timedelta(hours=1)),
            art("h12", base + timedelta(hours=2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h12", "h11", "h10b"})
        self.assertEqual(names(plan.prune), {"h10a"})

    def test_hourly_count_limits_buckets(self) -> None:
        base = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
        artifacts = [art(f"a{i}", base + timedelta(hours=i)) for i in range(6)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"a5", "a4"})
        self.assertEqual(len(plan.prune), 4)

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", datetime(2026, 5, 1, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2026, 5, 1, 0, 0, tzinfo=UTC)),
            art("after", datetime(2026, 5, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"after", "before"})
        self.assertEqual(names(plan.prune), {"early"})

    def test_weekly_boundary_sunday_to_monday(self) -> None:
        # 2026-05-03 is a Sunday; 2026-05-04 starts a new ISO week.
        artifacts = [
            art("sat", datetime(2026, 5, 2, 12, 0, tzinfo=UTC)),
            art("sun", datetime(2026, 5, 3, 23, 59, tzinfo=UTC)),
            art("mon", datetime(2026, 5, 4, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan", datetime(2026, 1, 15, tzinfo=UTC)),
            art("feb-early", datetime(2026, 2, 1, tzinfo=UTC)),
            art("feb-end", datetime(2026, 2, 28, 23, 59, tzinfo=UTC)),
            art("mar", datetime(2026, 3, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb-end"})
        self.assertEqual(names(plan.prune), {"jan", "feb-early"})

    def test_periods_combine_and_record_reasons(self) -> None:
        base = datetime(2026, 5, 10, 12, 0, tzinfo=UTC)
        artifacts = [art(f"d{i}", base - timedelta(days=i)) for i in range(40)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["d0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertIn("daily", plan.reasons["d2"])
        # 2026-05-03 (d7) is the newest artifact of the previous ISO week.
        self.assertEqual(plan.reasons["d7"], ("weekly",))
        # 2026-04-30 (d10) is the newest artifact of April.
        self.assertEqual(plan.reasons["d10"], ("monthly",))
        self.assertEqual(names(plan.keep), {"d0", "d1", "d2", "d7", "d10"})
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)

    def test_input_order_does_not_matter(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", base + timedelta(hours=i * 7)) for i in range(20)]
        policy = RetentionPolicy(hourly=2, daily=2, weekly=1, keep_latest=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


class TestTimezones(unittest.TestCase):
    def test_buckets_use_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 00:30 on Mar 1 at +02:00 is 22:30 on Feb 28 in UTC.
        artifacts = [
            art("feb-local-mar", datetime(2026, 3, 1, 0, 30, tzinfo=plus_two)),
            art("feb", datetime(2026, 2, 28, 10, 0, tzinfo=UTC)),
            art("jan", datetime(2026, 1, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-local-mar"})
        self.assertEqual(names(plan.prune), {"feb", "jan"})

    def test_ordering_compares_instants_across_offsets(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            # 08:00 at -05:00 is 13:00 UTC, newer than 12:00 UTC.
            art("newer", datetime(2026, 5, 1, 8, 0, tzinfo=minus_five)),
            art("older", datetime(2026, 5, 1, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), {"newer"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 5, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        self.artifacts = [art(f"a{i}", base + timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"a4", "a3"})
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"a4"})

    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("old-pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pin"})
        self.assertIn("old-pin", plan.protected)
        self.assertEqual(len(plan.prune), 5)

    def test_pinned_overrides_bucket_selection(self) -> None:
        # Both share a daily bucket; the older one would be pruned unless pinned.
        artifacts = [
            art("morning", datetime(2026, 5, 1, 8, 0, tzinfo=UTC), pinned=True),
            art("evening", datetime(2026, 5, 1, 20, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"morning", "evening"})
        self.assertEqual(plan.reasons["morning"], ("pinned",))
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_protected_in_prune(self) -> None:
        pinned = art("pin", datetime(2026, 5, 1, tzinfo=UTC), pinned=True)
        floor = art("floor", datetime(2026, 5, 2, tzinfo=UTC))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"floor"})))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"a{i}", base + timedelta(hours=i * 5), pinned=i % 7 == 0) for i in range(200)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=4),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = names(plan.prune)
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(names(plan.keep) | pruned, {a.name for a in artifacts})

    def test_invalid_inputs_rejected(self) -> None:
        ts = datetime(2026, 5, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", ts), art("dup", ts)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("neg", ts, size=-1)], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [
            art("a0", base, size=1_000),
            art("a1", base + timedelta(days=1), size=2_500, pinned=True),
            art("a2", base + timedelta(days=2), size=4_000),
            art("a3", base + timedelta(days=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"a0", "a2"})
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", datetime(2026, 5, 1, tzinfo=UTC), size=123)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
