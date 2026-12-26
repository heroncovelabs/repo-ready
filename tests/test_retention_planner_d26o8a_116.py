import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_116 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    UnsafePlanError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestPolicy(unittest.TestCase):
    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_rejects_non_int_counts(self) -> None:
        with self.assertRaises(TypeError):
            RetentionPolicy(hourly=1.5)  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
        artifacts = [
            art("h12a", base + timedelta(minutes=5)),
            art("h12b", base + timedelta(minutes=50)),
            art("h11", base - timedelta(minutes=30)),
            art("h10", base - timedelta(minutes=90)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h12b", "h11"])
        self.assertEqual(names(plan.prune), ["h12a", "h10"])

    def test_daily_weekly_monthly_counts(self) -> None:
        artifacts = [
            art("d0", datetime(2026, 3, 18, 9, tzinfo=UTC)),
            art("d1", datetime(2026, 3, 17, 9, tzinfo=UTC)),
            art("w1", datetime(2026, 3, 11, 9, tzinfo=UTC)),
            art("m1", datetime(2026, 2, 3, 9, tzinfo=UTC)),
            art("m2", datetime(2026, 1, 3, 9, tzinfo=UTC)),
        ]
        policy = RetentionPolicy(daily=2, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep), ["d0", "d1", "w1", "m1", "m2"])
        self.assertEqual(plan.reasons["d0"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d1"], ("daily",))
        self.assertEqual(plan.reasons["w1"], ("weekly",))
        self.assertEqual(plan.reasons["m1"], ("monthly",))

        plan = plan_retention(artifacts, RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d0"])
        self.assertEqual(names(plan.prune), ["d1", "w1", "m1", "m2"])

    def test_input_order_does_not_matter(self) -> None:
        base = datetime(2026, 3, 10, tzinfo=UTC)
        artifacts = [art(f"a{i}", base + timedelta(days=i)) for i in range(5)]
        policy = RetentionPolicy(daily=3, keep_latest=0)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(reversed(artifacts), policy)
        self.assertEqual(forward, backward)
        self.assertEqual(names(forward.keep), ["a4", "a3", "a2"])

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestTimezones(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 3, 10, 12))], RetentionPolicy())

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        early = art("early", datetime(2026, 3, 11, 1, 30, tzinfo=plus_two))
        late = art("late", datetime(2026, 3, 10, 22, 0, tzinfo=UTC))
        plan = plan_retention([early, late], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early"])
        self.assertEqual(names(plan.prune), ["late"])

    def test_equivalent_instants_order_by_utc(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        local = art("local", datetime(2026, 3, 10, 8, 0, tzinfo=minus_five))  # 13:00 UTC
        utc = art("utc", datetime(2026, 3, 10, 12, 59, tzinfo=UTC))
        plan = plan_retention([utc, local], RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["local"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        before = art("before", datetime(2026, 3, 10, 11, 59, 59, tzinfo=UTC))
        after = art("after", datetime(2026, 3, 10, 12, 0, 0, tzinfo=UTC))
        plan = plan_retention([before, after], RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_midnight_boundary(self) -> None:
        before = art("before", datetime(2026, 3, 10, 23, 59, 59, 999999, tzinfo=UTC))
        after = art("after", datetime(2026, 3, 11, 0, 0, tzinfo=UTC))
        plan = plan_retention([before, after], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_iso_week_starts_monday(self) -> None:
        sunday = art("sunday", datetime(2026, 3, 15, 23, 0, tzinfo=UTC))
        monday = art("monday", datetime(2026, 3, 16, 0, 0, tzinfo=UTC))
        saturday = art("saturday", datetime(2026, 3, 14, 12, 0, tzinfo=UTC))
        plan = plan_retention([sunday, monday, saturday], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["saturday"])

    def test_iso_week_spanning_new_year(self) -> None:
        # 2026-12-31 (Thursday) and 2027-01-01 (Friday) share ISO week 2026-W53.
        dec = art("dec", datetime(2026, 12, 31, 12, tzinfo=UTC))
        jan = art("jan", datetime(2027, 1, 1, 12, tzinfo=UTC))
        plan = plan_retention([dec, jan], RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan"])

    def test_month_boundary(self) -> None:
        feb = art("feb", datetime(2026, 2, 28, 23, 59, tzinfo=UTC))
        mar = art("mar", datetime(2026, 3, 1, 0, 0, tzinfo=UTC))
        plan = plan_retention([feb, mar], RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb"])
        plan = plan_retention([feb, mar], RetentionPolicy(monthly=1, keep_latest=0))
        self.assertEqual(names(plan.prune), ["feb"])


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        base = datetime(2026, 3, 1, tzinfo=UTC)
        self.artifacts = [
            art(f"b{i}", base + timedelta(days=i), size=10 * (i + 1), pinned=(i == 0))
            for i in range(6)
        ]

    def test_zero_counts_keep_pinned_and_safety_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b5", "b4", "b0"])
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertEqual(plan.reasons["b5"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b0", "b4", "b5"}))

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertIn("b5", names(plan.keep))

    def test_pinned_overrides_pruning(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b5", "b0"])
        self.assertNotIn("b0", names(plan.prune))

    def test_no_protected_artifact_is_pruned(self) -> None:
        artifacts = self.artifacts + [
            art("old-pin", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
        ]
        for keep_latest in range(4):
            plan = plan_retention(artifacts, RetentionPolicy(keep_latest=keep_latest))
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))

    def test_verify_rejects_pruned_pinned(self) -> None:
        pinned = self.artifacts[0]
        with self.assertRaises(UnsafePlanError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_rejects_pruned_protected(self) -> None:
        newest = self.artifacts[-1]
        bad = RetentionPlan(keep=(), prune=(newest,), protected=frozenset({newest.name}))
        with self.assertRaises(UnsafePlanError):
            verify_plan(bad)

    def test_verify_rejects_kept_and_pruned(self) -> None:
        item = self.artifacts[3]
        with self.assertRaises(UnsafePlanError):
            verify_plan(RetentionPlan(keep=(item,), prune=(item,)))


class TestReclaimedBytes(unittest.TestCase):
    def test_sums_pruned_sizes_only(self) -> None:
        base = datetime(2026, 3, 1, tzinfo=UTC)
        artifacts = [
            art("a", base, size=1_000),
            art("b", base + timedelta(days=1), size=2_500, pinned=True),
            art("c", base + timedelta(days=2), size=4_000),
            art("d", base + timedelta(days=3), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c", "a"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        base = datetime(2026, 3, 1, tzinfo=UTC)
        artifacts = [art(f"a{i}", base + timedelta(days=i), size=7) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestValidation(unittest.TestCase):
    def test_duplicate_names_rejected(self) -> None:
        when = datetime(2026, 3, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", when), art("x", when)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2026, 3, 1, tzinfo=UTC), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
