import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_179 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, moment: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, moment, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, 12, 0))

    def test_offset_timestamps_are_bucketed_in_utc(self) -> None:
        # 2026-01-02 01:30 at +02:00 is 2026-01-01 23:30 UTC, same day as "b".
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            art("a", datetime(2026, 1, 2, 1, 30, tzinfo=plus_two)),
            art("b", datetime(2026, 1, 1, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(names(plan.prune), ["b"])

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("utc", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
            art("est", datetime(2026, 1, 1, 8, 0, tzinfo=minus_five)),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["est"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            art("h11", datetime(2026, 3, 1, 11, 0, 0, tzinfo=UTC)),
            art("h10-late", datetime(2026, 3, 1, 10, 59, 59, tzinfo=UTC)),
            art("h10-early", datetime(2026, 3, 1, 10, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10-late"])
        self.assertEqual(names(plan.prune), ["h10-early"])

    def test_day_boundary_at_midnight(self) -> None:
        artifacts = [
            art("d2", datetime(2026, 3, 2, 0, 0, tzinfo=UTC)),
            art("d1", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC)),
            art("d1-old", datetime(2026, 3, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2", "d1"])

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            art("mon", datetime(2026, 3, 9, 0, 0, tzinfo=UTC)),  # Monday
            art("sun", datetime(2026, 3, 8, 23, 0, tzinfo=UTC)),  # Sunday
            art("tue", datetime(2026, 3, 3, 12, 0, tzinfo=UTC)),  # same week as sun
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["tue"])

    def test_iso_week_spanning_year_end(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [
            art("jan1", datetime(2027, 1, 1, 9, 0, tzinfo=UTC)),
            art("dec31", datetime(2026, 12, 31, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("apr", datetime(2026, 4, 1, 0, 0, tzinfo=UTC)),
            art("mar-end", datetime(2026, 3, 31, 23, 59, tzinfo=UTC)),
            art("mar-start", datetime(2026, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb", datetime(2026, 2, 15, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["apr", "mar-end"])
        self.assertEqual(names(plan.prune), ["mar-start", "feb"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 5, 31, 23, 0, tzinfo=UTC)
        artifacts = [art(f"b{i}", start - timedelta(hours=6 * i)) for i in range(40)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b1"], ("hourly",))
        self.assertIn("daily", plan.reasons["b4"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 40)
        self.assertTrue(set(names(plan.keep)).isdisjoint(names(plan.prune)))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 6, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", base - timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b0", "b1"])
        self.assertEqual(plan.reasons["b0"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b0"])

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = [*self.artifacts[:5], art("pinned-old", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["pinned-old"])
        self.assertEqual(plan.reasons["pinned-old"], ("pinned",))
        self.assertEqual(plan.protected, frozenset({"pinned-old"}))

    def test_pinned_kept_even_when_tier_would_prune_it(self) -> None:
        artifacts = [
            art("new", datetime(2026, 6, 1, 12, 0, tzinfo=UTC)),
            art("same-day", datetime(2026, 6, 1, 8, 0, tzinfo=UTC), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "same-day"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_tampered_plan(self) -> None:
        pinned = art("pin", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        tampered = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered, RetentionPolicy(keep_latest=0))

    def test_verify_plan_rejects_pruned_latest(self) -> None:
        newest, older = self.artifacts[0], self.artifacts[1]
        tampered = RetentionPlan(keep=(older,), prune=(newest,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered, RetentionPolicy(keep_latest=1))

    def test_verify_plan_rejects_overlap(self) -> None:
        item = self.artifacts[3]
        tampered = RetentionPlan(keep=(item,), prune=(item,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered, RetentionPolicy(keep_latest=0))

    def test_no_protected_artifact_pruned_across_policies(self) -> None:
        artifacts = [*self.artifacts, art("pin", datetime(2019, 1, 1, tzinfo=UTC), pinned=True)]
        for floor in range(0, 4):
            for daily in range(0, 4):
                plan = plan_retention(artifacts, RetentionPolicy(daily=daily, keep_latest=floor))
                self.assertTrue(plan.protected.isdisjoint(names(plan.prune)))
                self.assertIn("pin", names(plan.keep))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        base = datetime(2026, 6, 1, tzinfo=UTC)
        artifacts = [
            art("keep", base, size=1_000),
            art("drop1", base - timedelta(days=1), size=250),
            art("pin", base - timedelta(days=2), size=4_000, pinned=True),
            art("drop2", base - timedelta(days=3), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)
        self.assertEqual(plan.retained_bytes, 5_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art("a", datetime(2026, 1, 1, tzinfo=UTC), size=5)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2026, 1, 1, tzinfo=UTC), size=-1)

    def test_duplicate_names_rejected(self) -> None:
        moment = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", moment), art("a", moment + timedelta(hours=1))], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
