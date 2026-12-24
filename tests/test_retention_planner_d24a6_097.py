import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24a6_097 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionViolation,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTierClassification(unittest.TestCase):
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

    def test_daily_weekly_monthly_counts(self) -> None:
        artifacts = [
            art(f"d{day:02d}", datetime(2026, 1, day, 6, tzinfo=UTC))
            for day in range(1, 32)
        ] + [art("dec", datetime(2025, 12, 15, tzinfo=UTC))]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # daily: 31, 30, 29; weekly: newest in ISO week 5 (d31) and week 4 (d25);
        # monthly: January (d31) and December (dec).
        self.assertEqual(names(plan.keep), ["d31", "d30", "d29", "d25", "dec"])
        self.assertEqual(plan.reasons["d31"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d25"], ("weekly",))
        self.assertEqual(plan.reasons["dec"], ("monthly",))
        self.assertEqual(len(plan.prune), 27)

    def test_all_zero_keeps_only_safety_floor(self) -> None:
        artifacts = [
            art(f"a{i}", datetime(2026, 5, 1, tzinfo=UTC) + timedelta(days=i))
            for i in range(5)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.reasons["a4"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_and_day_boundary(self) -> None:
        artifacts = [
            art("before", datetime(2026, 6, 1, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2026, 6, 2, 0, 0, 0, tzinfo=UTC)),
        ]
        hourly = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        daily = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(hourly.keep), ["after", "before"])
        self.assertEqual(names(daily.keep), ["after", "before"])

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            art("sun", datetime(2026, 3, 8, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2026, 3, 9, 1, 0, tzinfo=UTC)),
            art("sat", datetime(2026, 3, 7, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spanning_new_year_is_one_bucket(self) -> None:
        artifacts = [
            art("jan1", datetime(2026, 1, 1, tzinfo=UTC)),
            art("dec29", datetime(2025, 12, 29, tzinfo=UTC)),
        ]
        weekly = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        monthly = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(weekly.keep), ["jan1"])
        self.assertEqual(names(monthly.keep), ["jan1", "dec29"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 01:30 at +02:00 is 23:30 UTC on the previous day.
            art("local", datetime(2026, 7, 2, 1, 30, tzinfo=plus_two)),
            art("utc", datetime(2026, 7, 1, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("east", datetime(2026, 7, 1, 12, 0, tzinfo=UTC)),
            art("west", datetime(2026, 7, 1, 8, 0, tzinfo=minus_five)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["west"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(
                [art("naive", datetime(2026, 7, 1, 12))], RetentionPolicy()
            )


class TestPinnedAndProtected(unittest.TestCase):
    def test_pinned_survives_zero_counts(self) -> None:
        artifacts = [
            art("old-pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
            art("mid", datetime(2025, 1, 1, tzinfo=UTC)),
            art("new", datetime(2026, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pin"])
        self.assertEqual(plan.reasons["old-pin"], ("pinned",))
        self.assertEqual(names(plan.prune), ["new", "mid"])

    def test_pinned_kept_even_when_tier_picks_newer(self) -> None:
        artifacts = [
            art("pin", datetime(2026, 2, 1, 1, tzinfo=UTC), pinned=True),
            art("newer", datetime(2026, 2, 1, 5, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "pin"])
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_pinned_or_protected(self) -> None:
        pinned = art("pin", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        floor = art("floor", datetime(2026, 1, 2, tzinfo=UTC))
        with self.assertRaises(RetentionViolation):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        with self.assertRaises(RetentionViolation):
            verify_plan(
                RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"floor"}))
            )

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            art(f"a{i:03d}", base + timedelta(hours=7 * i), pinned=i % 11 == 0)
            for i in range(200)
        ]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=3, daily=2, weekly=2, monthly=1, keep_latest=4)
        )
        pruned = set(names(plan.prune))
        self.assertTrue(pruned.isdisjoint(plan.protected))
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", datetime(2026, 4, 3, tzinfo=UTC), size=1_000),
            art("pin", datetime(2026, 4, 1, tzinfo=UTC), size=5_000, pinned=True),
            art("drop1", datetime(2026, 4, 2, tzinfo=UTC), size=250),
            art("drop2", datetime(2026, 3, 31, tzinfo=UTC), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [
            art("a", datetime(2026, 4, 1, tzinfo=UTC), size=10),
            art("b", datetime(2026, 4, 2, tzinfo=UTC), size=20),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(
                [art("x", datetime(2026, 1, 1, tzinfo=UTC), size=-1)], RetentionPolicy()
            )


if __name__ == "__main__":
    unittest.main()
