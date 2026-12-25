import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_184 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts, tz=UTC):
    return datetime(*parts, tzinfo=tz)


def art(name, created_at, size=100, pinned=False):
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts):
    return [a.name for a in artifacts]


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", at(2026, 1, 1, 10, 5)),
            art("b", at(2026, 1, 1, 10, 50)),
            art("c", at(2026, 1, 1, 11, 0)),
            art("d", at(2026, 1, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_hour_boundary_splits_buckets(self) -> None:
        artifacts = [
            art("before", at(2026, 1, 1, 10, 59, 59, 999999)),
            art("after", at(2026, 1, 1, 11, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_day_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("late", at(2026, 3, 1, 23, 59, 59)),
            art("early", at(2026, 3, 2, 0, 0, 0)),
            art("prev", at(2026, 3, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])
        self.assertEqual(names(plan.prune), ["prev"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        # 2026-01-04 is a Sunday, 2026-01-05 a Monday.
        artifacts = [
            art("mon", at(2026, 1, 5, 0, 0)),
            art("sun", at(2026, 1, 4, 23, 0)),
            art("sat", at(2026, 1, 3, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_weekly_iso_year_boundary(self) -> None:
        # 2027-01-01 (Friday) belongs to ISO week 53 of 2026, like 2026-12-28.
        artifacts = [
            art("jan1", at(2027, 1, 1, 8, 0)),
            art("dec28", at(2026, 12, 28, 8, 0)),
            art("dec27", at(2026, 12, 27, 8, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan1", "dec27"])
        self.assertEqual(names(plan.prune), ["dec28"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb", at(2026, 2, 1, 0, 0)),
            art("jan_end", at(2026, 1, 31, 23, 59)),
            art("jan_start", at(2026, 1, 1, 0, 0)),
            art("dec", at(2025, 12, 15, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb", "jan_end"])
        self.assertEqual(names(plan.prune), ["jan_start", "dec"])

    def test_tiers_combine_and_record_all_reasons(self) -> None:
        start = at(2026, 1, 1, 0, 0)
        artifacts = [art(f"h{i:03d}", start + timedelta(hours=i)) for i in range(24 * 40)]
        policy = RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        newest = names(sorted(artifacts, key=lambda a: a.created_at, reverse=True))
        self.assertEqual(
            plan.reasons[newest[0]], ("hourly", "daily", "weekly", "monthly")
        )
        kept = set(names(plan.keep))
        # Newest is Monday 2026-02-09 23:00.  3 hourly + 2 more daily (Feb 8 and 7
        # 23:00); weekly picks Sunday Feb 8 23:00, already kept; monthly adds Jan 31.
        self.assertEqual(plan.reasons["h935"], ("daily", "weekly"))
        self.assertEqual(len(kept), 6)
        self.assertIn("h743", kept)  # 2026-01-31 23:00, newest of January.
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_all_zero_counts_prune_everything_unprotected(self) -> None:
        artifacts = [art(f"x{i}", at(2026, 1, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 5)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_buckets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-03-02 01:30 +02:00 is 2026-03-01 23:30 UTC.
            art("local_next_day", at(2026, 3, 2, 1, 30, tz=plus_two)),
            art("utc_same_day", at(2026, 3, 1, 20, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local_next_day"])
        self.assertEqual(names(plan.prune), ["utc_same_day"])

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("ny", at(2026, 3, 1, 8, 0, tz=minus_five)),  # 13:00 UTC
            art("utc", at(2026, 3, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["ny"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("naive", datetime(2026, 1, 1, 0, 0))


class TestSafety(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("old_pinned", at(2020, 1, 1), pinned=True),
            art("new", at(2026, 1, 1)),
            art("mid", at(2024, 1, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old_pinned"])
        self.assertEqual(plan.reasons["old_pinned"], ("pinned",))
        self.assertIn("old_pinned", plan.protected)

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("winner", at(2026, 1, 1, 10, 50)),
            art("loser_pinned", at(2026, 1, 1, 10, 10), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["winner", "loser_pinned"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_kept_with_zero_counts(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 1, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(plan.reasons["b4"], ("latest",))

    def test_default_policy_keeps_one_latest(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("b", at(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b"])

    def test_floor_larger_than_input_keeps_all(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("b", at(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            art(f"a{i:03d}", start + timedelta(hours=7 * i), pinned=i % 11 == 0)
            for i in range(200)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, keep_latest=1),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))

    def test_verify_plan_rejects_pruned_pinned(self) -> None:
        pinned = art("p", at(2026, 1, 1), pinned=True)
        bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [pinned])

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        latest = art("l", at(2026, 1, 1))
        bad = RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [latest])

    def test_verify_plan_rejects_incomplete_partition(self) -> None:
        a = art("a", at(2026, 1, 1))
        b = art("b", at(2026, 1, 2))
        bad = RetentionPlan(keep=(a,), prune=(), protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, [a, b])


class TestBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep_latest", at(2026, 1, 3), size=1000),
            art("keep_pinned", at(2026, 1, 1), size=5000, pinned=True),
            art("drop1", at(2026, 1, 2), size=300),
            art("drop2", at(2025, 12, 1), size=45),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 345)
        self.assertEqual(plan.retained_bytes, 6000)

    def test_zero_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art("a", at(2026, 1, 1), size=10, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", at(2026, 1, 1), size=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("a", at(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
