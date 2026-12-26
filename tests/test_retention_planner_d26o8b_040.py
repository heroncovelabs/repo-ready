import unittest
from datetime import UTC, datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_040 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


BASE = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", BASE.replace(minute=50)),
            art("b", BASE.replace(minute=10)),
            art("c", BASE.replace(hour=11, minute=30)),
            art("d", BASE.replace(hour=10, minute=30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a", "c"])
        self.assertEqual(names(plan.prune), ["b", "d"])

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("after", datetime(2026, 3, 10, 0, 0, tzinfo=UTC)),
            art("before", datetime(2026, 3, 9, 23, 59, 59, tzinfo=UTC)),
            art("earlier", datetime(2026, 3, 9, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["earlier"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-03-09 is a Monday; 2026-03-08 is the Sunday before it.
        artifacts = [
            art("mon", datetime(2026, 3, 9, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2026, 3, 8, 23, 0, tzinfo=UTC)),
            art("sat", datetime(2026, 3, 7, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("apr", datetime(2026, 4, 1, 0, 0, tzinfo=UTC)),
            art("mar-end", datetime(2026, 3, 31, 23, 59, tzinfo=UTC)),
            art("mar-start", datetime(2026, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb", datetime(2026, 2, 15, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["apr", "mar-end"])
        self.assertEqual(names(plan.prune), ["mar-start", "feb"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        artifacts = [art(f"d{i}", BASE - timedelta(days=i)) for i in range(40)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["d0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d1"], ("daily",))
        # 2026-03-10 is a Tuesday, so d2 (Sunday) heads the previous ISO week.
        self.assertEqual(plan.reasons["d2"], ("daily", "weekly"))
        # d10 is 2026-02-28, the newest artifact in February.
        self.assertEqual(plan.reasons["d10"], ("monthly",))
        self.assertEqual(len(plan.keep), 4)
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

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("east", datetime(2026, 3, 10, 12, 0, tzinfo=UTC)),
            art("west", datetime(2026, 3, 10, 8, 0, tzinfo=minus_five)),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["west"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("naive", datetime(2026, 3, 10, 12, 0))


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a0", "a1"])
        self.assertEqual(plan.protected, frozenset({"a0", "a1"}))
        self.assertEqual(plan.reasons["a0"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("old", BASE - timedelta(days=1)), art("new", BASE)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = [
            art("new", BASE),
            art("pinned-old", BASE - timedelta(days=400), pinned=True),
            art("old", BASE - timedelta(days=300)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["pinned-old"])
        self.assertEqual(plan.reasons["pinned-old"], ("pinned",))
        self.assertNotIn("pinned-old", names(plan.prune))

    def test_pinned_override_within_bucket(self) -> None:
        artifacts = [
            art("newer", BASE.replace(minute=40)),
            art("pinned", BASE.replace(minute=5), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "pinned"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_pin(self) -> None:
        pinned = art("p", BASE, pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("latest", BASE)
        bad = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad)

    def test_no_guarded_artifact_pruned_across_policies(self) -> None:
        artifacts = [
            art(f"a{i}", BASE - timedelta(hours=7 * i), pinned=i % 5 == 0) for i in range(60)
        ]
        for keep_latest in (0, 1, 3):
            for count in (0, 1, 4):
                policy = RetentionPolicy(count, count, count, count, keep_latest)
                plan = plan_retention(artifacts, policy)
                verify_plan(plan)
                pruned = set(names(plan.prune))
                self.assertFalse(pruned & {a.name for a in artifacts if a.pinned})
                self.assertFalse(pruned & {f"a{i}" for i in range(keep_latest)})


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", BASE, size=1000),
            art("drop1", BASE - timedelta(hours=1), size=250),
            art("pin", BASE - timedelta(hours=2), size=5000, pinned=True),
            art("drop2", BASE - timedelta(hours=3), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", BASE, size=42)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("x", BASE, size=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", BASE), art("x", BASE - timedelta(hours=1))], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
