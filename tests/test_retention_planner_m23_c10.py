import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_c10 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
PLUS_TWO = timezone(timedelta(hours=2))
MINUS_FIVE = timezone(timedelta(hours=-5))


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, created_at, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class ValidationTest(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2026, 1, 1), 1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", at(2026, 1, 1), -1)

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("a", at(2026, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TimezoneTest(unittest.TestCase):
    def test_offsets_are_normalized_to_utc_before_bucketing(self) -> None:
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("late-utc", at(2026, 3, 10, 1, 30, tz=PLUS_TWO)),
            art("early-utc", at(2026, 3, 9, 0, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late-utc"])
        self.assertEqual(names(plan.prune), ["early-utc"])

    def test_ordering_uses_instant_not_wall_clock(self) -> None:
        # 20:00 at -05:00 (01:00 UTC next day) is newer than 23:00 UTC.
        artifacts = [
            art("utc", at(2026, 3, 9, 23, 0)),
            art("eastern", at(2026, 3, 9, 20, 0, tz=MINUS_FIVE)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["eastern"])


class BucketTest(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10-a", at(2026, 5, 1, 10, 5)),
            art("h10-b", at(2026, 5, 1, 10, 59, 59)),
            art("h11", at(2026, 5, 1, 11, 0, 0)),
            art("h09", at(2026, 5, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10-b"])
        self.assertEqual(names(plan.prune), ["h10-a", "h09"])

    def test_daily_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("before", at(2026, 5, 1, 23, 59, 59)),
            art("after", at(2026, 5, 2, 0, 0, 0)),
            art("older", at(2026, 4, 30, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["older"])

    def test_weekly_boundary_is_iso_monday(self) -> None:
        # 2026-05-03 is a Sunday; 2026-05-04 is a Monday.
        artifacts = [
            art("monday", at(2026, 5, 4, 0, 0)),
            art("sunday", at(2026, 5, 3, 23, 59)),
            art("saturday", at(2026, 5, 2, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["saturday"])

    def test_weekly_spans_year_boundary(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-01 (Fri) share ISO week 2026-W53.
        artifacts = [
            art("new-year", at(2027, 1, 1, 8, 0)),
            art("new-years-eve", at(2026, 12, 31, 8, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new-year"])
        self.assertEqual(names(plan.prune), ["new-years-eve"])

    def test_monthly_boundary(self) -> None:
        artifacts = [
            art("feb-end", at(2026, 2, 28, 23, 59, 59)),
            art("mar-start", at(2026, 3, 1, 0, 0, 0)),
            art("feb-mid", at(2026, 2, 14)),
            art("jan", at(2026, 1, 20)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar-start", "feb-end"])
        self.assertEqual(names(plan.prune), ["feb-mid", "jan"])

    def test_granularities_combine_and_record_reasons(self) -> None:
        start = at(2026, 6, 30, 12, 0)
        artifacts = [art(f"d{i}", start - timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(hourly=1, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["d0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d1"], ("daily",))
        # d2 is Sunday 2026-06-28, the newest artifact of the previous ISO week.
        self.assertEqual(plan.reasons["d2"], ("daily", "weekly"))
        # d30 is 2026-05-31, the newest artifact of May.
        self.assertEqual(plan.reasons["d30"], ("monthly",))
        self.assertEqual(names(plan.keep), ["d0", "d1", "d2", "d30"])
        self.assertEqual(len(plan.prune), 56)


class SafetyTest(unittest.TestCase):
    def test_zero_counts_still_keep_latest_floor(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 1, 1) + timedelta(hours=i)) for i in range(5)]
        policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, keep_latest=2)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.reasons["a4"], ("latest",))

    def test_pinned_override_survives_zero_counts(self) -> None:
        artifacts = [
            art("old-pinned", at(2020, 1, 1), pinned=True),
            art("new", at(2026, 1, 1)),
            art("mid", at(2024, 1, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(names(plan.prune), ["new", "mid"])

    def test_pinned_override_inside_pruned_bucket(self) -> None:
        artifacts = [
            art("newest", at(2026, 5, 1, 18)),
            art("pinned-same-day", at(2026, 5, 1, 9), pinned=True),
            art("same-day", at(2026, 5, 1, 8)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newest", "pinned-same-day"])
        self.assertEqual(names(plan.prune), ["same-day"])
        self.assertEqual(plan.protected_names, frozenset({"pinned-same-day"}))

    def test_no_pinned_or_protected_artifact_is_ever_pruned(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            art(f"a{i}", start + timedelta(hours=7 * i), pinned=i % 11 == 0)
            for i in range(200)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=5, daily=4, weekly=3, monthly=2, keep_latest=1),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & {a.name for a in artifacts if a.pinned})
            self.assertFalse(pruned & plan.protected_names)
            newest = sorted(artifacts, key=lambda a: a.created_at)[-policy.keep_latest :]
            if policy.keep_latest:
                self.assertFalse(pruned & {a.name for a in newest})

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("pinned", at(2020, 1, 1), pinned=True)
        newest = art("newest", at(2026, 1, 1))
        policy = RetentionPolicy(keep_latest=1)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(newest,), prune=(pinned,)), [pinned, newest], policy)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(pinned,), prune=(newest,)), [pinned, newest], policy)

    def test_verify_plan_rejects_incomplete_or_overlapping_plan(self) -> None:
        a = art("a", at(2026, 1, 2))
        b = art("b", at(2026, 1, 1))
        policy = RetentionPolicy(keep_latest=0)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(a,), prune=()), [a, b], policy)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(a, b), prune=(b,)), [a, b], policy)


class ReclaimedBytesTest(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 5, 3), size=1_000),
            art("drop-1", at(2026, 5, 2), size=250),
            art("drop-2", at(2026, 5, 1), size=4_096),
            art("pinned", at(2026, 4, 1), size=10_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 250 + 4_096)
        self.assertEqual(plan.to_dict()["reclaimed_bytes"], 4_346)

    def test_nothing_reclaimed_when_everything_is_kept(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 5, 1 + i), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=7))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3, keep_latest=2))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
