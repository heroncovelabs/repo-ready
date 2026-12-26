import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7c_104 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def _names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("a", _at(2026, 3, 1, 10, 5), 1),
            Artifact("b", _at(2026, 3, 1, 10, 55), 1),
            Artifact("c", _at(2026, 3, 1, 11, 0), 1),
            Artifact("d", _at(2026, 3, 1, 9, 30), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["c", "b"])
        self.assertEqual(_names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_daily_bucket_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            Artifact("before", _at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("after", _at(2026, 3, 2, 0, 0, 0), 1),
            Artifact("older", _at(2026, 3, 1, 0, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])
        self.assertEqual(_names(plan.prune), ["older"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        artifacts = [
            Artifact("sun", _at(2026, 3, 8, 23, 0), 1),  # Sunday, ISO week 10
            Artifact("mon", _at(2026, 3, 9, 1, 0), 1),  # Monday, ISO week 11
            Artifact("sat", _at(2026, 3, 7, 12, 0), 1),  # Saturday, ISO week 10
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["mon", "sun"])
        self.assertEqual(_names(plan.prune), ["sat"])

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            Artifact("jan-end", _at(2026, 1, 31, 23, 59), 1),
            Artifact("feb-start", _at(2026, 2, 1, 0, 0), 1),
            Artifact("jan-mid", _at(2026, 1, 15), 1),
            Artifact("dec", _at(2025, 12, 31), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["feb-start", "jan-end"])
        self.assertEqual(_names(plan.prune), ["jan-mid", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = _at(2026, 3, 31, 12)
        artifacts = [Artifact(f"b{i}", start - timedelta(days=i), 1) for i in range(60)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0))
        self.assertEqual(plan.reasons["b0"], ("daily", "weekly", "monthly"))
        # 2026-03-31 is a Tuesday; the newest build of the previous ISO week is Sunday b2.
        self.assertEqual(plan.reasons["b2"], ("daily", "weekly"))
        # Newest build of February 2026.
        self.assertEqual(plan.reasons["b31"], ("monthly",))
        self.assertEqual(_names(plan.keep), ["b0", "b1", "b2", "b31"])
        self.assertEqual(len(plan.prune), 56)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            # 2026-03-02 03:00 at +05:00 is 2026-03-01 22:00 UTC.
            Artifact("local", _at(2026, 3, 2, 3, 0, tz=plus_five), 1),
            Artifact("utc", _at(2026, 3, 1, 23, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["utc"])
        self.assertEqual(_names(plan.prune), ["local"])

    def test_naive_timestamp_is_rejected(self) -> None:
        artifacts = [Artifact("naive", datetime(2026, 3, 1, 12), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = _at(2026, 3, 1)
        self.artifacts = [
            Artifact(f"b{i}", start - timedelta(hours=i), 100 * (i + 1), pinned=(i == 7)) for i in range(10)
        ]

    def test_zero_counts_keep_latest_floor_and_pinned(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["b0", "b1", "b7"])
        self.assertEqual(plan.reasons["b7"], ("pinned",))
        self.assertEqual(plan.reasons["b0"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b0", "b1", "b7"}))

    def test_pinned_overrides_policy_with_no_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["b7"])
        self.assertNotIn("b7", _names(plan.prune))

    def test_verify_plan_rejects_pruned_protected_artifacts(self) -> None:
        pinned = self.artifacts[7]
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        latest = self.artifacts[0]
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"b0"})))

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        for keep_latest in range(4):
            for hourly in range(4):
                plan = plan_retention(self.artifacts, RetentionPolicy(hourly=hourly, keep_latest=keep_latest))
                pruned = set(_names(plan.prune))
                self.assertFalse(pruned & plan.protected)
                self.assertFalse(any(artifact.pinned for artifact in plan.prune))
                self.assertEqual(len(plan.keep) + len(plan.prune), len(self.artifacts))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("new", _at(2026, 3, 3), 1_000),
            Artifact("mid", _at(2026, 3, 2), 2_500),
            Artifact("old", _at(2026, 3, 1), 4_000, pinned=True),
            Artifact("oldest", _at(2026, 2, 28), 8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["mid", "oldest"])
        self.assertEqual(plan.reclaimed_bytes, 10_500)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [Artifact("only", _at(2026, 3, 1), 42)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("x", _at(2026, 3, 1), 1), Artifact("x", _at(2026, 3, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("x", _at(2026, 3, 1), -1)], RetentionPolicy())

    def test_empty_input_yields_empty_plan(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=5))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
