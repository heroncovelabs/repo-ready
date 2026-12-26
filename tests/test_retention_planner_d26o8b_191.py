import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_191 import (
    PERIODS,
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    planRetention,
    verifyRetentionPlan,
)

UTC = timezone.utc


def at(year: int, month: int, day: int, hour: int = 0, minute: int = 0, tz: timezone = UTC) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestGfsClassification(unittest.TestCase):
    def test_empty_input_produces_empty_plan(self) -> None:
        plan = planRetention([], RetentionPolicy(hourly=3, daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_hourly_keeps_newest_artifact_per_hour(self) -> None:
        artifacts = [
            art("h10-a", at(2026, 3, 1, 10, 5)),
            art("h10-b", at(2026, 3, 1, 10, 50)),
            art("h11-a", at(2026, 3, 1, 11, 15)),
            art("h12-a", at(2026, 3, 1, 12, 0)),
        ]
        plan = planRetention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h12-a", "h11-a"])
        self.assertEqual(names(plan.prune), ["h10-b", "h10-a"])

    def test_daily_weekly_monthly_counts(self) -> None:
        start = at(2026, 1, 1, 12)
        artifacts = [art(f"d{offset:02d}", start + timedelta(days=offset)) for offset in range(60)]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = planRetention(artifacts, policy)
        # Newest is 2026-03-01 (Sunday): days Mar 1, Feb 28, Feb 27; ISO weeks of
        # Mar 1 and Feb 22; months March and February.
        self.assertEqual(names(plan.keep), ["d59", "d58", "d57", "d52"])
        self.assertEqual(plan.reasons["d59"], ("daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["d58"], ("daily", "monthly"))
        self.assertEqual(plan.reasons["d52"], ("weekly",))
        self.assertEqual(len(plan.prune), 56)

    def test_periods_are_independent_and_sparse_history_skips_gaps(self) -> None:
        artifacts = [
            art("jan", at(2025, 1, 15)),
            art("apr", at(2025, 4, 15)),
            art("sep", at(2025, 9, 15)),
        ]
        plan = planRetention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["sep", "apr"])
        self.assertEqual(names(plan.prune), ["jan"])

    def test_ties_on_timestamp_are_broken_by_name(self) -> None:
        moment = at(2026, 5, 5, 5)
        plan = planRetention([art("a", moment), art("b", moment)], RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["b"])
        self.assertEqual(names(plan.prune), ["a"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary_splits_buckets(self) -> None:
        artifacts = [art("before", at(2026, 3, 1, 9, 59)), art("after", at(2026, 3, 1, 10, 0))]
        plan = planRetention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])

    def test_midnight_splits_daily_buckets(self) -> None:
        artifacts = [
            art("late", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC)),
            art("early", at(2026, 3, 2, 0, 0)),
        ]
        plan = planRetention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["early", "late"])

    def test_iso_week_starts_on_monday(self) -> None:
        artifacts = [
            art("sunday", at(2026, 3, 1, 23)),
            art("monday", at(2026, 3, 2, 1)),
        ]
        plan = planRetention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        plan = planRetention(artifacts, RetentionPolicy(weekly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday"])

    def test_iso_week_spans_year_end(self) -> None:
        # 2025-12-29 (Mon) and 2026-01-01 (Thu) share ISO week 2026-W01.
        artifacts = [art("dec", at(2025, 12, 29)), art("jan", at(2026, 1, 1))]
        plan = planRetention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan"])
        self.assertEqual(names(plan.prune), ["dec"])

    def test_month_boundary_splits_monthly_buckets(self) -> None:
        artifacts = [
            art("feb-end", datetime(2026, 2, 28, 23, 59, 59, tzinfo=UTC)),
            art("mar-start", at(2026, 3, 1)),
        ]
        plan = planRetention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar-start", "feb-end"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # 2026-03-02 03:00+05:00 is 2026-03-01 22:00 UTC, the same UTC day as "utc".
        artifacts = [
            art("utc", at(2026, 3, 1, 23)),
            art("offset", at(2026, 3, 2, 3, tz=plus_five)),
        ]
        plan = planRetention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["utc"])
        self.assertEqual(names(plan.prune), ["offset"])

    def test_ordering_uses_absolute_time_across_offsets(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("west", at(2026, 3, 1, 20, tz=minus_eight)),  # 2026-03-02 04:00 UTC
            art("utc", at(2026, 3, 2, 1)),
        ]
        plan = planRetention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["west"])

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            planRetention([art("naive", datetime(2026, 3, 1))], RetentionPolicy())


class TestPinnedAndSafetyFloor(unittest.TestCase):
    def test_zero_counts_still_keep_latest_floor(self) -> None:
        artifacts = [art(f"b{index}", at(2026, 3, 1, index)) for index in range(5)]
        plan = planRetention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.reasons, {"b4": ("latest",), "b3": ("latest",)})
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))

    def test_default_floor_keeps_newest_artifact(self) -> None:
        artifacts = [art("old", at(2026, 1, 1)), art("new", at(2026, 2, 1))]
        plan = planRetention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new"])

    def test_pinned_artifact_survives_zero_counts(self) -> None:
        artifacts = [
            art("release", at(2024, 6, 1), pinned=True),
            art("nightly-1", at(2026, 3, 1)),
            art("nightly-2", at(2026, 3, 2)),
        ]
        plan = planRetention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertIn("release", plan.protected)

    def test_pinned_override_does_not_consume_gfs_buckets(self) -> None:
        artifacts = [
            art("pinned-old", at(2026, 3, 1, 1), pinned=True),
            art("mid", at(2026, 3, 1, 2)),
            art("new", at(2026, 3, 2, 1)),
        ]
        plan = planRetention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "mid", "pinned-old"])
        self.assertEqual(plan.reasons["pinned-old"], ("pinned",))

    def test_pinned_and_latest_reasons_combine(self) -> None:
        plan = planRetention([art("only", at(2026, 3, 1), pinned=True)], RetentionPolicy(daily=1))
        self.assertEqual(plan.reasons["only"], ("pinned", "latest", "daily"))

    def test_floor_larger_than_history_keeps_everything(self) -> None:
        artifacts = [art("a", at(2026, 3, 1)), art("b", at(2026, 3, 2))]
        plan = planRetention(artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_is_ever_pruned(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            art(f"a{index:03d}", start + timedelta(hours=7 * index), pinned=index % 11 == 0)
            for index in range(200)
        ]
        for policy in (
            RetentionPolicy(keep_latest=0),
            RetentionPolicy(keep_latest=3),
            RetentionPolicy(hourly=5, daily=4, weekly=3, monthly=2, keep_latest=2),
        ):
            plan = planRetention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected)
            self.assertFalse(any(artifact.pinned for artifact in plan.prune))
            self.assertEqual(len(plan.keep) + len(plan.prune), len(artifacts))


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_and_retained_bytes(self) -> None:
        artifacts = [
            art("a", at(2026, 3, 1, 1), size=1_000),
            art("b", at(2026, 3, 1, 2), size=2_500),
            art("c", at(2026, 3, 1, 3), size=4_000, pinned=True),
            art("d", at(2026, 3, 2, 1), size=7_000),
        ]
        plan = planRetention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["d", "c"])
        self.assertEqual(plan.reclaimed_bytes, 3_500)
        self.assertEqual(plan.retained_bytes, 11_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art("a", at(2026, 3, 1), size=10), art("b", at(2026, 3, 2), size=20)]
        plan = planRetention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.retained_bytes, 30)

    def test_zero_byte_artifacts_are_allowed(self) -> None:
        artifacts = [art("empty", at(2026, 3, 1), size=0), art("new", at(2026, 3, 2), size=5)]
        plan = planRetention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.prune), ["empty"])
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestVerification(unittest.TestCase):
    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("pinned", at(2026, 3, 1), pinned=True)
        plan = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaisesRegex(AssertionError, "pinned"):
            verifyRetentionPlan(plan, [pinned])

    def test_verify_rejects_pruned_protected_artifact(self) -> None:
        latest = art("latest", at(2026, 3, 1))
        plan = RetentionPlan(keep=(), prune=(latest,), reasons={}, protected=frozenset({"latest"}))
        with self.assertRaisesRegex(AssertionError, "protected"):
            verifyRetentionPlan(plan, [latest])

    def test_verify_rejects_incomplete_partition(self) -> None:
        first, second = art("a", at(2026, 3, 1)), art("b", at(2026, 3, 2))
        plan = RetentionPlan(keep=(second,), prune=(), reasons={"b": ("latest",)}, protected=frozenset({"b"}))
        with self.assertRaisesRegex(AssertionError, "cover"):
            verifyRetentionPlan(plan, [first, second])


class TestValidation(unittest.TestCase):
    def test_policy_rejects_negative_or_non_integer_counts(self) -> None:
        for field in (*PERIODS, "keep_latest"):
            for bad in (-1, 1.5, True, "2"):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    RetentionPolicy(**{field: bad})

    def test_duplicate_names_are_rejected(self) -> None:
        artifacts = [art("x", at(2026, 3, 1)), art("x", at(2026, 3, 2))]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            planRetention(artifacts, RetentionPolicy())

    def test_negative_size_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "size_bytes"):
            planRetention([art("x", at(2026, 3, 1), size=-1)], RetentionPolicy())

    def test_non_artifact_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            planRetention([{"name": "x"}], RetentionPolicy())  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
