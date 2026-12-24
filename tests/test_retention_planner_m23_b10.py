import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_b10 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, *when: int, size: int = 100, pinned: bool = False, tz=UTC) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=tz), size, pinned)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", 2026, 1, 1, size=-1)

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", 2026, 1, 1), art("a", 2026, 1, 2)], RetentionPolicy())


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            art("h11-late", 2026, 3, 1, 11, 59, 59),
            art("h11-early", 2026, 3, 1, 11, 0, 0),
            art("h10-late", 2026, 3, 1, 10, 59, 59),
            art("h9", 2026, 3, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11-late", "h10-late"])
        self.assertEqual(names(plan.prune), ["h11-early", "h9"])

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("d2-midnight", 2026, 3, 2, 0, 0, 0),
            art("d1-end", 2026, 3, 1, 23, 59, 59),
            art("d1-start", 2026, 3, 1, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2-midnight", "d1-end"])
        self.assertEqual(names(plan.prune), ["d1-start"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        artifacts = [
            art("mon", 2026, 3, 2, 0, 0),  # Monday, new ISO week
            art("sun", 2026, 3, 1, 23, 0),  # Sunday, previous ISO week
            art("sat", 2026, 2, 28, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("apr1", 2026, 4, 1, 0, 0),
            art("mar31", 2026, 3, 31, 23, 59),
            art("mar1", 2026, 3, 1, 0, 0),
            art("feb", 2026, 2, 15),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["apr1", "mar31"])
        self.assertEqual(names(plan.prune), ["mar1", "feb"])

    def test_counts_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 1, 31, 12, tzinfo=UTC)
        artifacts = [
            Artifact(f"b{i:02d}", start - timedelta(days=i), 10) for i in range(40)
        ]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b00"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b02"], ("daily",))
        # 2026-01-31 is a Saturday; the previous ISO week ends Sunday 2026-01-25.
        self.assertEqual(plan.reasons["b06"], ("weekly",))
        self.assertEqual(plan.reasons["b31"], ("monthly",))
        self.assertEqual(names(plan.keep), ["b00", "b01", "b02", "b06", "b31"])
        self.assertEqual(len(plan.prune), 35)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        eastern = timezone(timedelta(hours=-5))
        artifacts = [
            # 2026-03-01 23:30 at -05:00 is 2026-03-02 04:30 UTC.
            art("late-local", 2026, 3, 1, 23, 30, tz=eastern),
            art("utc-day2", 2026, 3, 2, 1, 0),
            art("utc-day1", 2026, 3, 1, 12, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late-local"])
        self.assertEqual(names(plan.prune), ["utc-day2", "utc-day1"])

    def test_ordering_uses_instants_not_wall_clock(self) -> None:
        plus_ten = timezone(timedelta(hours=10))
        artifacts = [
            art("wall-later", 2026, 3, 1, 15, 0, tz=plus_ten),  # 05:00 UTC
            art("wall-earlier", 2026, 3, 1, 6, 0),  # 06:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["wall-earlier"])


class TestProtection(unittest.TestCase):
    def test_zero_counts_still_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", 2026, 1, i + 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.reasons["a4"], ("latest",))
        self.assertEqual(len(plan.prune), 3)

    def test_pinned_overrides_zero_counts(self) -> None:
        artifacts = [
            art("new", 2026, 6, 1),
            art("old-pinned", 2020, 1, 1, pinned=True),
            art("old", 2020, 1, 2),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(names(plan.prune), ["new", "old"])

    def test_pinned_kept_alongside_bucket_winner(self) -> None:
        artifacts = [
            art("winner", 2026, 3, 1, 18),
            art("pinned-same-day", 2026, 3, 1, 9, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["winner", "pinned-same-day"])
        self.assertEqual(plan.prune, ())

    def test_no_pinned_or_latest_artifact_is_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            Artifact(f"x{i}", start + timedelta(hours=7 * i), 1, pinned=i % 5 == 0)
            for i in range(60)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=3))
        pruned = set(names(plan.prune))
        self.assertFalse(any(a.pinned for a in plan.prune))
        self.assertTrue({"x59", "x58", "x57"}.isdisjoint(pruned))
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", 2026, 1, 1, pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), reasons={})
        with self.assertRaises(AssertionError):
            bad.verify()


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 1, 3, size=1_000),
            art("drop1", 2026, 1, 2, size=250),
            art("pin", 2026, 1, 1, 12, size=4_000, pinned=True),
            art("drop2", 2026, 1, 1, size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention([art("only", 2026, 1, 1, size=5)], RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan_retention([], RetentionPolicy()).reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
