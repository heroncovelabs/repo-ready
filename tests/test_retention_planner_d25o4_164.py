import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_164 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def _art(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def _names(artifacts):
    return [a.name for a in artifacts]


class TestTierClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            _art("a", base + timedelta(minutes=50)),
            _art("b", base + timedelta(minutes=10)),
            _art("c", base - timedelta(minutes=5)),
            _art("d", base - timedelta(hours=1, minutes=30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["a", "c"])
        self.assertEqual(_names(plan.prune), ["b", "d"])

    def test_daily_weekly_monthly_counts(self) -> None:
        start = datetime(2026, 1, 1, 6, 0, tzinfo=UTC)
        artifacts = [_art(f"d{i:03d}", start + timedelta(days=i)) for i in range(90)]
        plan = plan_retention(
            artifacts, RetentionPolicy(daily=3, weekly=2, monthly=3, keep_latest=0)
        )
        reasons = plan.reasons
        self.assertEqual(
            sorted(n for n, why in reasons.items() if "daily" in why),
            ["d087", "d088", "d089"],
        )
        # 2026-03-31 (d089) is a Tuesday; previous ISO week ends Sunday 03-29 (d087).
        self.assertEqual(
            sorted(n for n, why in reasons.items() if "weekly" in why), ["d087", "d089"]
        )
        # Newest per month: March 31, February 28, January 31.
        self.assertEqual(
            sorted(n for n, why in reasons.items() if "monthly" in why),
            ["d030", "d058", "d089"],
        )
        self.assertEqual(len(plan.keep) + len(plan.prune), 90)

    def test_zero_counts_prune_all_but_floor(self) -> None:
        base = datetime(2026, 5, 1, tzinfo=UTC)
        artifacts = [_art(str(i), base + timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(_names(plan.keep), ["4", "3"])
        self.assertEqual(plan.reasons["4"], ("latest",))

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        early = _art("early", datetime(2026, 6, 2, 1, 30, tzinfo=plus_two))
        late = _art("late", datetime(2026, 6, 1, 23, 45, tzinfo=UTC))
        plan = plan_retention([early, late], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["late"])
        self.assertEqual(_names(plan.prune), ["early"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([_art("n", datetime(2026, 1, 1))], RetentionPolicy())


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        before = _art("before", datetime(2026, 4, 1, 23, 59, 59, tzinfo=UTC))
        after = _art("after", datetime(2026, 4, 2, 0, 0, 0, tzinfo=UTC))
        plan = plan_retention([before, after], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["after", "before"])

    def test_iso_week_starts_monday(self) -> None:
        sunday = _art("sun", datetime(2026, 3, 8, 23, 0, tzinfo=UTC))
        monday = _art("mon", datetime(2026, 3, 9, 1, 0, tzinfo=UTC))
        saturday = _art("sat", datetime(2026, 3, 7, 12, 0, tzinfo=UTC))
        plan = plan_retention(
            [sunday, monday, saturday], RetentionPolicy(weekly=2, keep_latest=0)
        )
        self.assertEqual(_names(plan.keep), ["mon", "sun"])
        self.assertEqual(_names(plan.prune), ["sat"])

    def test_iso_week_spans_new_year(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        dec = _art("dec", datetime(2026, 12, 31, 10, 0, tzinfo=UTC))
        jan = _art("jan", datetime(2027, 1, 1, 10, 0, tzinfo=UTC))
        plan = plan_retention([dec, jan], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["jan"])
        monthly = plan_retention([dec, jan], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(_names(monthly.keep), ["jan", "dec"])


class TestSafety(unittest.TestCase):
    def test_pinned_survives_zero_counts(self) -> None:
        base = datetime(2026, 2, 1, tzinfo=UTC)
        artifacts = [
            _art("old-pinned", base, pinned=True),
            _art("mid", base + timedelta(days=1)),
            _art("new", base + timedelta(days=2)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(_names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertIn("old-pinned", plan.protected)

    def test_pinned_overrides_tier_pruning(self) -> None:
        base = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)
        artifacts = [
            _art("new", base + timedelta(minutes=30)),
            _art("same-hour-pinned", base, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(_names(plan.keep), ["new", "same-hour-pinned"])
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_pruned(self) -> None:
        base = datetime(2026, 1, 1, tzinfo=UTC)
        artifacts = [
            _art(f"a{i}", base + timedelta(hours=7 * i), pinned=i % 5 == 0)
            for i in range(40)
        ]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=1, daily=2, weekly=1, monthly=1, keep_latest=3)
        )
        pruned = set(_names(plan.prune))
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(a.pinned for a in plan.prune))
        self.assertTrue({"a39", "a38", "a37"} <= plan.protected)

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = _art("p", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
        unsafe = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(unsafe)
        floor = dataclasses.replace(pinned, pinned=False)
        unsafe = RetentionPlan(keep=(), prune=(floor,), reasons={}, protected=frozenset({"p"}))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(unsafe)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        base = datetime(2026, 7, 1, tzinfo=UTC)
        artifacts = [
            _art("keep", base + timedelta(days=3), size=1_000),
            _art("pin", base, size=5_000, pinned=True),
            _art("x", base + timedelta(days=1), size=250),
            _art("y", base + timedelta(days=2), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(_names(plan.prune), ["y", "x"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        only = _art("only", datetime(2026, 7, 1, tzinfo=UTC), size=42)
        self.assertEqual(plan_retention([only], RetentionPolicy()).reclaimed_bytes, 0)

    def test_invalid_inputs_rejected(self) -> None:
        ts = datetime(2026, 7, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([_art("a", ts, size=-1)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([_art("a", ts), _art("a", ts)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
