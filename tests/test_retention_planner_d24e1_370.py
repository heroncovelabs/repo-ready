import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_370 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def _art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour_and_splits_on_boundary(self) -> None:
        artifacts = [
            _art("h10-early", _at(2024, 5, 1, 10, 5)),
            _art("h10-late", _at(2024, 5, 1, 10, 59, 59)),
            _art("h11-start", _at(2024, 5, 1, 11, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(plan.keep_names, {"h11-start", "h10-late"})
        self.assertEqual(plan.prune_names, {"h10-early"})

    def test_hourly_count_limits_number_of_buckets(self) -> None:
        start = _at(2024, 5, 1, 0)
        artifacts = [_art(f"b{i}", start + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, keep_latest=0))
        self.assertEqual(plan.keep_names, {"b4", "b3", "b2"})
        self.assertEqual(plan.prune_names, {"b1", "b0"})

    def test_daily_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            _art("d1-noon", _at(2024, 5, 1, 12)),
            _art("d1-last", _at(2024, 5, 1, 23, 59, 59)),
            _art("d2-first", _at(2024, 5, 2, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(plan.keep_names, {"d2-first", "d1-last"})
        self.assertEqual(plan.prune_names, {"d1-noon"})

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        # 2024-05-05 is a Sunday, 2024-05-06 a Monday.
        artifacts = [
            _art("w18-sat", _at(2024, 5, 4, 12)),
            _art("w18-sun", _at(2024, 5, 5, 23, 59)),
            _art("w19-mon", _at(2024, 5, 6, 0, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(plan.keep_names, {"w19-mon", "w18-sun"})
        self.assertEqual(plan.prune_names, {"w18-sat"})

    def test_monthly_boundary(self) -> None:
        artifacts = [
            _art("jan-mid", _at(2024, 1, 15)),
            _art("jan-end", _at(2024, 1, 31, 23, 59)),
            _art("feb-start", _at(2024, 2, 1, 0, 0)),
            _art("mar", _at(2024, 3, 10)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(plan.keep_names, {"mar", "feb-start"})
        self.assertEqual(plan.prune_names, {"jan-mid", "jan-end"})

    def test_periods_combine_and_record_reasons(self) -> None:
        artifacts = [
            _art("now", _at(2024, 5, 10, 12)),
            _art("earlier-today", _at(2024, 5, 10, 8)),
            _art("yesterday", _at(2024, 5, 9, 8)),
            _art("last-month", _at(2024, 4, 2)),
        ]
        policy = RetentionPolicy(hourly=1, daily=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.keep_names, {"now", "yesterday", "last-month"})
        self.assertEqual(plan.reasons["now"], ("hourly", "daily", "monthly"))
        self.assertEqual(plan.reasons["yesterday"], ("daily",))
        self.assertEqual(plan.reasons["last-month"], ("monthly",))
        self.assertNotIn("earlier-today", plan.reasons)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalized_to_utc_buckets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30+02:00 on Jan 1 is 23:30 UTC on Dec 31 of the previous year.
        artifacts = [
            _art("local-new-year", _at(2024, 1, 1, 1, 30, tz=plus_two)),
            _art("utc-dec-31", _at(2023, 12, 31, 20)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, monthly=5, keep_latest=0))
        self.assertEqual(plan.keep_names, {"local-new-year"})
        self.assertEqual(plan.prune_names, {"utc-dec-31"})

    def test_ordering_uses_absolute_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            _art("utc-noon", _at(2024, 5, 1, 12)),
            _art("est-eight", _at(2024, 5, 1, 8, tz=minus_five)),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual([a.name for a in plan.keep], ["est-eight"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact(name="naive", created_at=datetime(2024, 5, 1), size_bytes=1)


class TestSafety(unittest.TestCase):
    def test_pinned_kept_with_all_counts_zero(self) -> None:
        artifacts = [
            _art("old-pinned", _at(2020, 1, 1), pinned=True),
            _art("new", _at(2024, 5, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(plan.keep_names, {"old-pinned"})
        self.assertEqual(plan.prune_names, {"new"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            _art("same-hour-old", _at(2024, 5, 1, 10, 1), pinned=True),
            _art("same-hour-new", _at(2024, 5, 1, 10, 50)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(plan.keep_names, {"same-hour-old", "same-hour-new"})
        self.assertEqual(plan.prune, ())

    def test_latest_floor_applies_when_counts_zero(self) -> None:
        start = _at(2024, 5, 1)
        artifacts = [_art(f"a{i}", start + timedelta(minutes=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(plan.keep_names, {"a4", "a3"})
        self.assertEqual(plan.prune_names, {"a0", "a1", "a2"})
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [_art("x", _at(2024, 1, 1)), _art("y", _at(2024, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.keep_names, {"y"})

    def test_verify_plan_rejects_pruning_pinned(self) -> None:
        pinned = _art("pinned", _at(2024, 1, 1), pinned=True)
        unsafe = RetentionPlan(keep=(), prune=(pinned,))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(unsafe, [pinned], RetentionPolicy(keep_latest=0))

    def test_verify_plan_rejects_pruning_latest(self) -> None:
        newest = _art("newest", _at(2024, 1, 2))
        older = _art("older", _at(2024, 1, 1))
        unsafe = RetentionPlan(keep=(older,), prune=(newest,))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(unsafe, [newest, older], RetentionPolicy(keep_latest=1))

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = _at(2024, 1, 1)
        artifacts = [
            _art(f"a{i}", start + timedelta(hours=7 * i), pinned=i % 9 == 0)
            for i in range(200)
        ]
        policy = RetentionPolicy(hourly=3, daily=4, weekly=2, monthly=1, keep_latest=5)
        plan = plan_retention(artifacts, policy)
        latest = {f"a{i}" for i in range(195, 200)}
        pinned = {a.name for a in artifacts if a.pinned}
        self.assertFalse((latest | pinned) & plan.prune_names)
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes_only(self) -> None:
        artifacts = [
            _art("keep-latest", _at(2024, 5, 3), size=1_000),
            _art("pruned-1", _at(2024, 5, 2), size=250),
            _art("pinned", _at(2024, 5, 1), size=9_999, pinned=True),
            _art("pruned-2", _at(2024, 4, 30), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.prune_names, {"pruned-1", "pruned-2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self) -> None:
        artifacts = [_art("only", _at(2024, 5, 1), size=42)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_duplicate_names_rejected(self) -> None:
        artifacts = [_art("dup", _at(2024, 1, 1)), _art("dup", _at(2024, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact(name="bad", created_at=_at(2024, 1, 1), size_bytes=-1)


if __name__ == "__main__":
    unittest.main()
