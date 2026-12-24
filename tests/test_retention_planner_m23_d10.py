import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_d10 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(items: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in items]


class TestBucketing(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2024, 5, 1, 10, 0, tzinfo=UTC)
        artifacts = [
            art("a", base + timedelta(minutes=5)),
            art("b", base + timedelta(minutes=45)),
            art("c", base + timedelta(hours=1, minutes=10)),
            art("d", base + timedelta(hours=2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d", "c"])
        self.assertEqual(names(plan.prune), ["b", "a"])

    def test_hour_boundary(self) -> None:
        artifacts = [
            art("before", datetime(2024, 5, 1, 0, 59, 59, tzinfo=UTC)),
            art("after", datetime(2024, 5, 1, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_day_boundary(self) -> None:
        artifacts = [
            art("mon_late", datetime(2024, 5, 6, 23, 59, tzinfo=UTC)),
            art("tue_early", datetime(2024, 5, 7, 0, 0, tzinfo=UTC)),
            art("tue_noon", datetime(2024, 5, 7, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tue_noon", "mon_late"])
        self.assertEqual(names(plan.prune), ["tue_early"])

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            art("sun", datetime(2024, 5, 12, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 5, 13, 1, 0, tzinfo=UTC)),
            art("sat", datetime(2024, 5, 11, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jan31", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb1", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan15", datetime(2024, 1, 15, tzinfo=UTC)),
            art("dec", datetime(2023, 12, 20, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb1", "jan31"])
        self.assertEqual(names(plan.prune), ["jan15", "dec"])

    def test_combined_policy_records_reasons(self) -> None:
        base = datetime(2024, 3, 31, 12, 0, tzinfo=UTC)
        artifacts = [art(f"b{i}", base - timedelta(days=i)) for i in range(60)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        )
        self.assertEqual(plan.reasons["b0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b2"], ("daily",))
        # 2024-03-24 is the Sunday ending the previous ISO week.
        self.assertEqual(plan.reasons["b7"], ("weekly",))
        # 2024-02-29 is the newest artifact of February.
        self.assertEqual(plan.reasons["b31"], ("monthly",))
        self.assertEqual(len(plan.keep), 5)
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)


class TestTimezones(unittest.TestCase):
    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2024-01-01 01:30+02:00 is 2023-12-31 23:30 UTC: still December.
            art("local_new_year", datetime(2024, 1, 1, 1, 30, tzinfo=plus_two)),
            art("dec_utc", datetime(2023, 12, 31, 20, 0, tzinfo=UTC)),
            art("jan_utc", datetime(2024, 1, 1, 0, 30, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan_utc", "local_new_year"])
        self.assertEqual(names(plan.prune), ["dec_utc"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2024, 1, 1))], RetentionPolicy())


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        self.artifacts = [art(f"b{i}", base - timedelta(days=i), size=10 * (i + 1)) for i in range(5)]

    def test_zero_counts_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b0", "b1"])
        self.assertEqual(plan.protected, frozenset({"b0", "b1"}))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b0"])

    def test_pinned_overrides_zero_counts(self) -> None:
        self.artifacts[4] = art("b4", self.artifacts[4].created_at, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["b4"])
        self.assertEqual(plan.reasons["b4"], ("pinned",))
        self.assertNotIn("b4", names(plan.prune))

    def test_pinned_outside_bucket_window_kept(self) -> None:
        self.artifacts[3] = art("b3", self.artifacts[3].created_at, pinned=True)
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=1, keep_latest=1))
        self.assertEqual(names(plan.keep), ["b0", "b3"])
        self.assertEqual(plan.protected, frozenset({"b0", "b3"}))

    def test_verify_rejects_plan_deleting_protected(self) -> None:
        pinned = art("pin", datetime(2024, 1, 1, tzinfo=UTC), pinned=True)
        newest = art("new", datetime(2024, 2, 1, tzinfo=UTC))
        bad = RetentionPlan(keep=(newest,), prune=(pinned,))
        with self.assertRaisesRegex(ValueError, "pin"):
            verify_plan(bad, [pinned, newest], RetentionPolicy(keep_latest=1))
        floor_violation = RetentionPlan(keep=(pinned,), prune=(newest,))
        with self.assertRaisesRegex(ValueError, "new"):
            verify_plan(floor_violation, [pinned, newest], RetentionPolicy(keep_latest=1))

    def test_verify_rejects_incomplete_plan(self) -> None:
        newest = art("new", datetime(2024, 2, 1, tzinfo=UTC))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=()), [newest], RetentionPolicy(keep_latest=0))


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        artifacts = [
            art("keep", base, size=1_000),
            art("old1", base - timedelta(days=1), size=250),
            art("old2", base - timedelta(days=2), size=750),
            art("pin", base - timedelta(days=3), size=5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["old1", "old2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        artifacts = [art(f"b{i}", base - timedelta(hours=i)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        ts = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", ts), art("x", ts)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2024, 1, 1, tzinfo=UTC), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
