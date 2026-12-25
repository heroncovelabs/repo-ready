import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_140 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            Artifact("h10-a", at(2026, 3, 1, 10, 5), 10),
            Artifact("h10-b", at(2026, 3, 1, 10, 55), 10),
            Artifact("h11", at(2026, 3, 1, 11, 0), 10),
            Artifact("h09", at(2026, 3, 1, 9, 30), 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h11", "h10-b"])
        self.assertEqual(names(plan.prune), ["h10-a", "h09"])
        self.assertEqual(plan.reasons["h10-b"], ("hourly",))

    def test_daily_bucket_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            Artifact("before-midnight", at(2026, 3, 1, 23, 59, 59), 1),
            Artifact("after-midnight", at(2026, 3, 2, 0, 0, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after-midnight", "before-midnight"])

        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after-midnight"])
        self.assertEqual(names(plan.prune), ["before-midnight"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        # 2026-03-01 is a Sunday, 2026-03-02 a Monday.
        artifacts = [
            Artifact("sunday", at(2026, 3, 1, 12), 1),
            Artifact("saturday", at(2026, 2, 28, 12), 1),
            Artifact("monday", at(2026, 3, 2, 12), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["saturday"])

    def test_weekly_across_year_boundary(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-03 (Sun) share ISO week 2026-W53.
        artifacts = [
            Artifact("dec31", at(2026, 12, 31, 8), 1),
            Artifact("jan03", at(2027, 1, 3, 8), 1),
            Artifact("jan04", at(2027, 1, 4, 8), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan04", "jan03"])
        self.assertEqual(names(plan.prune), ["dec31"])

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            Artifact("jan-end", at(2026, 1, 31, 23, 59), 1),
            Artifact("feb-start", at(2026, 2, 1, 0, 0), 1),
            Artifact("feb-mid", at(2026, 2, 15), 1),
            Artifact("dec", at(2025, 12, 20), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb-mid", "jan-end"])
        self.assertEqual(names(plan.prune), ["feb-start", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = at(2026, 3, 31, 23)
        artifacts = [Artifact(f"a{i:03d}", start - timedelta(hours=8 * i), 100) for i in range(300)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=3, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["a000"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a001"], ("hourly",))
        self.assertEqual(plan.reasons["a003"], ("daily",))
        kept_months = {a.timestamp.month for a in plan.keep if "monthly" in plan.reasons[a.name]}
        self.assertEqual(kept_months, {3, 2, 1})
        self.assertEqual(len(plan.keep) + len(plan.prune), 300)

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [Artifact(f"a{i}", at(2026, 3, 1 + i), 1) for i in range(10)]
        policy = RetentionPolicy(daily=3)
        self.assertEqual(
            plan_retention(artifacts, policy),
            plan_retention(list(reversed(artifacts)), policy),
        )


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-03-02 01:30 at +02:00 is 2026-03-01 23:30 UTC.
            Artifact("local-next-day", at(2026, 3, 2, 1, 30, tz=plus_two), 1),
            Artifact("utc-same-day", at(2026, 3, 1, 22, 0), 1),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local-next-day"])
        self.assertEqual(names(plan.prune), ["utc-same-day"])

    def test_ordering_uses_instants_not_wall_clock(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            Artifact("wall-later", at(2026, 3, 1, 12, tz=UTC), 1),
            Artifact("instant-later", at(2026, 3, 1, 9, tz=minus_five), 1),  # 14:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["instant-later"])

    def test_naive_timestamp_rejected(self) -> None:
        artifacts = [Artifact("naive", datetime(2026, 3, 1, 12), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_zero_counts_still_keep_latest_floor(self) -> None:
        artifacts = [Artifact(f"a{i}", at(2026, 3, 1, i), 1) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["a4", "a3"])
        self.assertEqual(plan.protected, frozenset({"a4", "a3"}))

    def test_default_policy_keeps_newest_artifact(self) -> None:
        artifacts = [Artifact(f"a{i}", at(2026, 3, 1, i), 1) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a2"])

    def test_pinned_kept_even_with_zero_counts_and_no_floor(self) -> None:
        artifacts = [
            Artifact("old-release", at(2020, 1, 1), 500, pinned=True),
            Artifact("new", at(2026, 3, 1), 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old-release"])
        self.assertEqual(names(plan.prune), ["new"])
        self.assertEqual(plan.reasons["old-release"], ("pinned",))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            Artifact("same-day-early", at(2026, 3, 1, 1), 10, pinned=True),
            Artifact("same-day-late", at(2026, 3, 1, 20), 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["same-day-late", "same-day-early"])
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_ever_pruned(self) -> None:
        start = at(2026, 6, 1)
        artifacts = [
            Artifact(f"a{i:03d}", start - timedelta(hours=7 * i), 1, pinned=i % 17 == 0) for i in range(300)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=5),
            RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, keep_latest=3),
        ):
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertFalse(pruned & set(names(plan.keep)))

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = Artifact("pinned", at(2026, 3, 1), 1, pinned=True)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        floor = Artifact("floor", at(2026, 3, 1), 1)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"floor"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            Artifact("keep", at(2026, 3, 3), 1_000),
            Artifact("drop-1", at(2026, 3, 2), 250),
            Artifact("drop-2", at(2026, 3, 1), 4_096),
            Artifact("pinned", at(2026, 2, 1), 9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 250 + 4_096)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [Artifact(f"a{i}", at(2026, 3, 1 + i), 100) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=-1)

    def test_duplicate_names_rejected(self) -> None:
        artifacts = [Artifact("dup", at(2026, 3, 1), 1), Artifact("dup", at(2026, 3, 2), 1)]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([Artifact("a", at(2026, 3, 1), -1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
