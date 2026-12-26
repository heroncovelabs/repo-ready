import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_091 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    UnsafePlanError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_rejects_negative_size_and_counts(self) -> None:
        with self.assertRaises(ValueError):
            art("a", 2026, 1, 1, size=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", 2026, 5, 1, 10, 5),
            art("h10b", 2026, 5, 1, 10, 50),
            art("h11", 2026, 5, 1, 11, 0),
            art("h09", 2026, 5, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a", "h09"])

    def test_combined_policy(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"d{i:03}", start + timedelta(days=i), 10) for i in range(90)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=7, weekly=4, monthly=3, keep_latest=0))
        kept = set(names(plan.keep))
        self.assertTrue({f"d{i:03}" for i in range(83, 90)} <= kept)
        # Newest of each month: Jan 31 (d030), Feb 28 (d058), Mar 31 (d089).
        self.assertTrue({"d030", "d058", "d089"} <= kept)
        self.assertEqual(len(plan.keep) + len(plan.prune), 90)
        self.assertIn("monthly", plan.reasons["d058"])

    def test_zero_counts_keep_only_latest(self) -> None:
        artifacts = [art(f"a{i}", 2026, 1, i + 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.reasons["a4"], ("latest",))


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [art("before", 2026, 5, 1, 10, 59, 59), art("after", 2026, 5, 1, 11, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_day_boundary(self) -> None:
        artifacts = [art("late", 2026, 5, 1, 23, 59, 59), art("early", 2026, 5, 2, 0, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early"])
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])

    def test_iso_week_starts_monday(self) -> None:
        # 2026-05-03 is a Sunday, 2026-05-04 a Monday.
        artifacts = [art("sun", 2026, 5, 3, 23), art("mon", 2026, 5, 4, 1), art("sat", 2026, 5, 2)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spans_year_end(self) -> None:
        # 2026-12-31 and 2027-01-01 both fall in ISO week 2026-W53.
        artifacts = [art("dec31", 2026, 12, 31), art("jan01", 2027, 1, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan01"])

    def test_month_boundary(self) -> None:
        artifacts = [art("feb", 2026, 2, 28, 23, 59), art("mar", 2026, 3, 1, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus2 = timezone(timedelta(hours=2))
        # 00:30 local on 1 March is 22:30 UTC on 28 February.
        local = art("local", 2026, 3, 1, 0, 30, tz=plus2)
        feb = art("feb", 2026, 2, 28, 12)
        mar = art("mar", 2026, 3, 1, 1)
        plan = plan_retention([local, feb, mar], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "local"])
        self.assertEqual(names(plan.prune), ["feb"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus5 = timezone(timedelta(hours=-5))
        # 20:00 at UTC-5 is 01:00 UTC the next day: newer than 23:00 UTC.
        western = art("western", 2026, 6, 1, 20, tz=minus5)
        utc = art("utc", 2026, 6, 1, 23)
        plan = plan_retention([utc, western], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["western"])


class TestSafety(unittest.TestCase):
    def test_pinned_survives_zero_counts(self) -> None:
        artifacts = [
            art("old-pinned", 2025, 1, 1, pinned=True),
            art("mid", 2026, 1, 1),
            art("new", 2026, 6, 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(plan.protected, frozenset({"old-pinned"}))

    def test_pinned_overrides_bucket_loss(self) -> None:
        artifacts = [
            art("h10-pinned", 2026, 5, 1, 10, 5, pinned=True),
            art("h10-newer", 2026, 5, 1, 10, 50),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h10-newer", "h10-pinned"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_with_zero_counts(self) -> None:
        artifacts = [art(f"a{i}", 2026, 1, 1, i) for i in range(4)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a3"])
        self.assertEqual(plan.protected, frozenset({"a3"}))

    def test_no_protected_artifact_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:03}", start + timedelta(hours=7 * i), 1, pinned=i % 13 == 0)
            for i in range(200)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=2, keep_latest=5))
        pruned = set(names(plan.prune))
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_rejects_unsafe_plan(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        floor = art("f", 2026, 1, 2)
        with self.assertRaises(UnsafePlanError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), protected=frozenset()))
        with self.assertRaises(UnsafePlanError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"f"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("new", 2026, 3, 3, size=1_000),
            art("mid", 2026, 3, 2, size=2_500),
            art("old", 2026, 3, 1, size=4_000),
            art("pinned", 2026, 2, 1, size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 6_500)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", 2026, 1, 1, size=500)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
