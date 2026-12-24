import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_b10 import (
    Artifact,
    RetentionPolicy,
    RetentionSafetyError,
    _verify,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts) -> list[str]:
    return [a.name for a in artifacts]


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 1, 1, 10, 0),
            art("b", 2026, 1, 1, 10, 59, 59),
            art("c", 2026, 1, 1, 11, 0),
            art("d", 2026, 1, 1, 9, 30),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons, {"c": ("hourly",), "b": ("hourly",)})

    def test_daily_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("late", 2026, 3, 1, 23, 59, 59),
            art("midnight", 2026, 3, 2, 0, 0),
            art("earlier", 2026, 3, 1, 8, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight", "late"])
        self.assertEqual(names(plan.prune), ["earlier"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        artifacts = [
            art("sun", 2026, 1, 4, 23, 0),  # Sunday, ISO week 1
            art("mon", 2026, 1, 5, 0, 0),  # Monday, ISO week 2
            art("sat", 2026, 1, 3, 12, 0),  # Saturday, ISO week 1
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_weekly_bucket_spans_year_boundary(self) -> None:
        artifacts = [
            art("dec31", 2024, 12, 31, 12, 0),  # ISO 2025-W01
            art("dec29", 2024, 12, 29, 12, 0),  # ISO 2024-W52
            art("dec30", 2024, 12, 30, 12, 0),  # ISO 2025-W01
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["dec31"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("jan31", 2026, 1, 31, 23, 59),
            art("feb1", 2026, 2, 1, 0, 0),
            art("jan1", 2026, 1, 1, 0, 0),
            art("dec", 2025, 12, 15, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb1", "jan31"])
        self.assertEqual(names(plan.prune), ["jan1", "dec"])

    def test_counts_skip_empty_buckets(self) -> None:
        artifacts = [art("new", 2026, 5, 10, 0, 0), art("old", 2026, 5, 1, 0, 0)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old"])

    def test_combined_policy_merges_reasons(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"build-{i:03d}", start + timedelta(hours=6 * i), 10) for i in range(4 * 60)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=4, daily=7, weekly=4, monthly=3, keep_latest=1))
        newest = artifacts[-1].name
        self.assertEqual(plan.reasons[newest], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))
        self.assertTrue(set(names(plan.keep)).isdisjoint(names(plan.prune)))
        months = {a.created_at_utc.month for a in plan.keep if "monthly" in plan.reasons[a.name]}
        self.assertEqual(len(months), 3)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # 2026-01-02 01:00+05:00 is 2026-01-01 20:00 UTC, same day as "utc".
        artifacts = [
            art("utc", 2026, 1, 1, 22, 0),
            art("offset", 2026, 1, 2, 1, 0, tz=plus_five),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["utc"])
        self.assertEqual(names(plan.prune), ["offset"])
        self.assertEqual(plan.prune[0].created_at_utc, datetime(2026, 1, 1, 20, 0, tzinfo=UTC))

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("naive", datetime(2026, 1, 1), 1)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"b{i}", 2026, 1, 1, i, 0) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.reasons, {"b4": ("latest",), "b3": ("latest",)})

    def test_pinned_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("release", 2025, 6, 1, 0, 0, pinned=True),
            art("new", 2026, 1, 1, 0, 0),
            art("mid", 2025, 12, 1, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertEqual(names(plan.prune), ["new", "mid"])

    def test_pinned_overrides_bucket_pruning(self) -> None:
        artifacts = [
            art("newest", 2026, 1, 1, 10, 30),
            art("pinned-same-hour", 2026, 1, 1, 10, 0, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newest", "pinned-same-hour"])
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [Artifact(f"a{i}", start + timedelta(hours=5 * i), 1, pinned=i % 17 == 0) for i in range(300)]
        for policy in (RetentionPolicy(keep_latest=0), RetentionPolicy(daily=3, keep_latest=4)):
            plan = plan_retention(artifacts, policy)
            self.assertFalse(any(a.pinned for a in plan.prune))
            latest = sorted(artifacts, key=lambda a: a.created_at)[-policy.keep_latest :] if policy.keep_latest else []
            self.assertTrue(set(names(latest)) <= set(names(plan.keep)))

    def test_verify_rejects_protected_prune(self) -> None:
        pinned = art("p", 2026, 1, 1, 0, 0, pinned=True)
        floor = art("f", 2026, 1, 2, 0, 0)
        with self.assertRaises(RetentionSafetyError):
            _verify((pinned,), set())
        with self.assertRaises(RetentionSafetyError):
            _verify((floor,), {"f"})
        _verify((floor,), set())


class TestBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", 2026, 1, 3, 0, 0, size=1_000),
            art("drop1", 2026, 1, 2, 0, 0, size=250),
            art("pin", 2026, 1, 1, 12, 0, size=4_096, pinned=True),
            art("drop2", 2026, 1, 1, 0, 0, size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1_000)
        self.assertEqual(plan.retained_bytes, 5_096)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art("a", 2026, 1, 1, 0, 0, size=5), art("b", 2026, 1, 2, 0, 0, size=7)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("x", 2026, 1, 1, 0, 0, size=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", 2026, 1, 1, 0, 0), art("x", 2026, 1, 2, 0, 0)], RetentionPolicy())

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
