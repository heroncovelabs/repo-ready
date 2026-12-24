import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_d10 import (
    Artifact,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


def assert_safe(test: unittest.TestCase, plan, artifacts) -> None:
    pruned = set(names(plan.prune))
    test.assertEqual(set(names(plan.keep)) | pruned, set(names(artifacts)))
    test.assertFalse(set(names(plan.keep)) & pruned)
    for artifact in artifacts:
        if artifact.pinned or artifact.name in plan.protected:
            test.assertNotIn(artifact.name, pruned)


class TestTimestamps(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2024, 1, 1))

    def test_offsets_are_normalised_to_utc(self) -> None:
        # 23:30 at UTC-05:00 is 04:30 UTC on the next day.
        eastern = timezone(timedelta(hours=-5))
        artifacts = [
            Artifact("late-local", at(2024, 3, 1, 23, 30, tz=eastern)),
            Artifact("utc-same-day", at(2024, 3, 2, 1, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late-local"])
        self.assertEqual(names(plan.prune), ["utc-same-day"])

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            Artifact("wall-later", at(2024, 1, 1, 11, 0, tz=plus_two)),  # 09:00Z
            Artifact("wall-earlier", at(2024, 1, 1, 10, 0)),  # 10:00Z
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["wall-earlier"])


class TestBuckets(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        artifacts = [
            Artifact("h13-end", at(2024, 5, 1, 13, 59, 59)),
            Artifact("h13-start", at(2024, 5, 1, 13, 0, 0)),
            Artifact("h12-end", at(2024, 5, 1, 12, 59, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h13-end", "h12-end"])
        self.assertEqual(names(plan.prune), ["h13-start"])

    def test_daily_boundary_at_midnight(self) -> None:
        artifacts = [
            Artifact("d2-midnight", at(2024, 5, 2, 0, 0, 0)),
            Artifact("d1-last", at(2024, 5, 1, 23, 59, 59)),
            Artifact("d1-noon", at(2024, 5, 1, 12, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d2-midnight", "d1-last"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2024-01-01 is a Monday; 2023-12-31 is the Sunday before it.
        artifacts = [
            Artifact("mon", at(2024, 1, 1, 0, 0)),
            Artifact("sun", at(2023, 12, 31, 23, 0)),
            Artifact("sat", at(2023, 12, 30, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(plan.reasons["sun"], ("weekly",))

    def test_monthly_boundary(self) -> None:
        artifacts = [
            Artifact("mar", at(2024, 3, 1, 0, 0)),
            Artifact("feb-leap", at(2024, 2, 29, 23, 59)),
            Artifact("feb-early", at(2024, 2, 1, 0, 0)),
            Artifact("jan", at(2024, 1, 15, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb-leap"])
        self.assertEqual(names(plan.prune), ["feb-early", "jan"])

    def test_rules_combine_and_record_reasons(self) -> None:
        start = at(2024, 6, 30, 23, 0)
        artifacts = [
            Artifact(f"b{i:03d}", start - timedelta(hours=6 * i)) for i in range(400)
        ]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b000"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b001"], ("hourly",))
        kept = {name for name, why in plan.reasons.items() if "monthly" in why}
        months = {a.created_utc.month for a in plan.keep if a.name in kept}
        self.assertEqual(months, {6, 5, 4})
        assert_safe(self, plan, artifacts)

    def test_counts_beyond_available_buckets_keep_everything(self) -> None:
        artifacts = [Artifact(f"a{i}", at(2024, 1, 1 + i)) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10, keep_latest=0))
        self.assertEqual(plan.prune, ())

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestSafety(unittest.TestCase):
    def test_pinned_survives_zero_counts(self) -> None:
        artifacts = [
            Artifact("new", at(2024, 1, 3)),
            Artifact("mid", at(2024, 1, 2)),
            Artifact("old-pinned", at(2024, 1, 1), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertIn("old-pinned", plan.protected)
        assert_safe(self, plan, artifacts)

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            Artifact("day-winner", at(2024, 1, 1, 18)),
            Artifact("day-loser-pinned", at(2024, 1, 1, 6), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["day-winner", "day-loser-pinned"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_survives_zero_counts(self) -> None:
        artifacts = [Artifact(f"a{i}", at(2024, 1, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))
        assert_safe(self, plan, artifacts)

    def test_default_policy_keeps_newest(self) -> None:
        artifacts = [Artifact("old", at(2023, 1, 1)), Artifact("new", at(2024, 1, 1))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("a", at(2024, 1, 1)), Artifact("a", at(2024, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_safety_error_is_runtime_error(self) -> None:
        self.assertTrue(issubclass(RetentionSafetyError, RuntimeError))

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_only_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep-latest", at(2024, 1, 4), size_bytes=1000),
            Artifact("prune-a", at(2024, 1, 3), size_bytes=250),
            Artifact("keep-pinned", at(2024, 1, 2), size_bytes=4096, pinned=True),
            Artifact("prune-b", at(2024, 1, 1), size_bytes=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["prune-a", "prune-b"])
        self.assertEqual(plan.reclaimed_bytes, 1000)
        assert_safe(self, plan, artifacts)

    def test_nothing_reclaimed_when_all_protected(self) -> None:
        artifacts = [
            Artifact("a", at(2024, 1, 2), size_bytes=10),
            Artifact("b", at(2024, 1, 1), size_bytes=20, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", at(2024, 1, 1), size_bytes=-1)


if __name__ == "__main__":
    unittest.main()
