import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_179 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestGfsClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", 2026, 3, 1, 10, 5),
            art("h10b", 2026, 3, 1, 10, 45),
            art("h11", 2026, 3, 1, 11, 0),
            art("h09", 2026, 3, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a", "h09"])

    def test_daily_weekly_monthly_combine(self) -> None:
        start = datetime(2026, 1, 1, 12, tzinfo=UTC)
        artifacts = [Artifact(f"d{i:02d}", start + timedelta(days=i), 10) for i in range(70)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0))
        kept = set(names(plan.keep))
        # Daily: the three newest days.
        self.assertTrue({"d69", "d68", "d67"} <= kept)
        # Weekly: d69 is Wed 2026-03-11 (ISO week 11); week 10 ends Sun 2026-03-08 = d66.
        self.assertIn("d66", kept)
        # Monthly: newest of March (d69), February (2026-02-28 = d58), January (2026-01-31 = d30).
        self.assertTrue({"d58", "d30"} <= kept)
        self.assertEqual(kept, {"d69", "d68", "d67", "d66", "d58", "d30"})
        self.assertEqual(plan.reasons["d69"], ("daily", "weekly", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 70)

    def test_fewer_buckets_than_count_keeps_all_bucket_heads(self) -> None:
        artifacts = [art("a", 2026, 5, 1), art("b", 2026, 5, 2)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10, keep_latest=0))
        self.assertEqual(names(plan.prune), [])

    def test_output_independent_of_input_order(self) -> None:
        artifacts = [art(f"x{i}", 2026, 6, 1 + i % 5, i % 24) for i in range(20)]
        policy = RetentionPolicy(hourly=4, daily=2, keep_latest=1)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(artifacts[::-1], policy))


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [art("before", 2026, 3, 1, 9, 59, 59), art("after", 2026, 3, 1, 10, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_midnight_splits_days(self) -> None:
        artifacts = [
            art("late", 2026, 3, 1, 23, 59, 59),
            art("early", 2026, 3, 1, 0, 0, 0),
            art("midnight", 2026, 3, 2, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight", "late"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_iso_week_starts_monday(self) -> None:
        # 2026-03-08 is a Sunday, 2026-03-09 a Monday.
        artifacts = [
            art("sun", 2026, 3, 8, 23),
            art("sat", 2026, 3, 7, 12),
            art("mon", 2026, 3, 9, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spans_year_end(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 53 of 2026.
        artifacts = [art("dec31", 2026, 12, 31, 12), art("jan01", 2027, 1, 1, 12)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan01"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("feb", 2026, 2, 28, 23, 59),
            art("feb_early", 2026, 2, 1),
            art("mar", 2026, 3, 1, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb"])


class TestTimezones(unittest.TestCase):
    def test_offsets_normalised_to_utc_buckets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("local", 2026, 3, 2, 1, 30, tz=plus_two),
            art("utc", 2026, 3, 1, 22, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("naive", datetime(2026, 3, 1), 1)], RetentionPolicy())

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 20:00 at -05:00 is 01:00 UTC next day, newer than 23:00 UTC.
        artifacts = [art("west", 2026, 3, 1, 20, tz=minus_five), art("utc", 2026, 3, 1, 23)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["west"])


class TestSafety(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("old_pinned", 2025, 1, 1, pinned=True),
            art("newest", 2026, 3, 1),
            art("middle", 2025, 6, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old_pinned"])
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))
        self.assertIn("old_pinned", plan.protected)

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [art("newer", 2026, 3, 1, 10, 50), art("older", 2026, 3, 1, 10, 5, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "older"])
        self.assertEqual(names(plan.prune), [])

    def test_latest_floor_with_zero_counts(self) -> None:
        artifacts = [art(f"b{i}", 2026, 3, 1, i) for i in range(6)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b5", "b4"])
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [art("a", 2026, 1, 1), art("b", 2026, 1, 2)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b"])

    def test_floor_larger_than_input(self) -> None:
        artifacts = [art("a", 2026, 1, 1), art("b", 2026, 1, 2)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=5))
        self.assertEqual(names(plan.prune), [])

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"z{i:03d}", start + timedelta(hours=7 * i), i, pinned=i % 13 == 0) for i in range(200)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, keep_latest=0),
            RetentionPolicy(hourly=5, daily=3, weekly=2, monthly=1, keep_latest=4),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        plan = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
        with self.assertRaisesRegex(ValueError, "protected"):
            verify_plan(plan, [pinned])

    def test_verify_plan_rejects_pruned_floor(self) -> None:
        latest = art("l", 2026, 1, 1)
        plan = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"}))
        with self.assertRaisesRegex(ValueError, "protected"):
            verify_plan(plan, [latest])

    def test_verify_plan_rejects_missing_artifact(self) -> None:
        a, b = art("a", 2026, 1, 1), art("b", 2026, 1, 2)
        plan = RetentionPlan(keep=(a,), prune=(), protected=frozenset())
        with self.assertRaisesRegex(ValueError, "partition"):
            verify_plan(plan, [a, b])


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_and_retained_bytes(self) -> None:
        artifacts = [
            art("new", 2026, 3, 3, size=1_000),
            art("mid", 2026, 3, 2, size=2_500),
            art("old", 2026, 3, 1, size=4_000),
            art("pin", 2026, 2, 1, size=8_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 6_500)
        self.assertEqual(plan.retained_bytes, 9_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art("a", 2026, 1, 1, size=5), art("b", 2026, 1, 2, size=7)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
