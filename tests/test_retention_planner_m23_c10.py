import dataclasses
import unittest
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from repo_ready.retention_planner_m23_c10 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)


def art(name: str, when: datetime, size: int = 1, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


def only(**counts: int) -> RetentionPolicy:
    return RetentionPolicy(keep_latest=0, **counts)


class TestBuckets(unittest.TestCase):
    def assert_kept(
        self, artifacts: list[Artifact], policy: RetentionPolicy, expected: list[str]
    ) -> None:
        self.assertEqual(names(plan_retention(artifacts, policy).keep), expected)

    def test_hour_boundary(self) -> None:
        items = [
            art("a", utc(2026, 3, 1, 9, 59, 59)),
            art("b", utc(2026, 3, 1, 10, 0, 0)),
            art("c", utc(2026, 3, 1, 10, 59, 59)),
        ]
        self.assert_kept(items, only(hourly=2), ["c", "a"])

    def test_day_boundary(self) -> None:
        items = [
            art("a", utc(2026, 3, 1, 23, 59, 59)),
            art("b", utc(2026, 3, 2, 0, 0, 0)),
            art("c", utc(2026, 3, 2, 23, 0, 0)),
        ]
        self.assert_kept(items, only(daily=2), ["c", "a"])

    def test_iso_week_spans_year_boundary(self) -> None:
        items = [
            art("sun", utc(2026, 12, 27, 23)),
            art("mon", utc(2026, 12, 28)),
            art("jan", utc(2027, 1, 3, 23)),
        ]
        self.assert_kept(items, only(weekly=5), ["jan", "sun"])

    def test_month_boundary(self) -> None:
        items = [
            art("jan", utc(2026, 1, 31, 23, 59, 59)),
            art("feb1", utc(2026, 2, 1)),
            art("feb2", utc(2026, 2, 28)),
        ]
        self.assert_kept(items, only(monthly=2), ["feb2", "jan"])

    def test_empty_buckets_do_not_consume_counts(self) -> None:
        items = [art("old", utc(2020, 1, 1)), art("new", utc(2026, 1, 1))]
        self.assert_kept(items, only(daily=2), ["new", "old"])

    def test_non_utc_offsets_bucket_in_utc(self) -> None:
        east = timezone(timedelta(hours=2))
        items = [
            # 2026-03-01 23:30 UTC despite the local date of 2 March.
            art("east", datetime(2026, 3, 2, 1, 30, tzinfo=east)),
            art("utc", utc(2026, 3, 1, 12)),
        ]
        self.assert_kept(items, only(daily=2), ["east"])

    def test_dst_fall_back_orders_by_instant(self) -> None:
        zone = ZoneInfo("America/New_York")
        items = [
            # 05:50 UTC, then 06:10 UTC although its wall clock reads earlier.
            art("a", datetime(2026, 11, 1, 1, 50, tzinfo=zone)),
            art("b", datetime(2026, 11, 1, 1, 10, fold=1, tzinfo=zone)),
        ]
        self.assert_kept(items, RetentionPolicy(keep_latest=1), ["b"])
        for tier in ("hourly", "daily", "weekly", "monthly"):
            with self.subTest(tier=tier):
                self.assert_kept(items, only(**{tier: 1}), ["b"])

    def test_tiers_combine_and_reasons_are_ordered(self) -> None:
        items = [
            art("new", utc(2026, 5, 10, 12)),
            art("mid", utc(2026, 5, 9, 12)),
            art("old", utc(2026, 4, 1, 12)),
        ]
        plan = plan_retention(
            items, RetentionPolicy(hourly=1, daily=2, weekly=1, monthly=2)
        )
        self.assertEqual(
            plan.reasons,
            (
                ("new", ("latest", "hourly", "daily", "weekly", "monthly")),
                ("mid", ("daily",)),
                ("old", ("monthly",)),
            ),
        )
        self.assertEqual(plan.prune, ())


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("v1", utc(2026, 1, 1), 100, pinned=True),
            art("v2", utc(2026, 1, 2), 20),
            art("v3", utc(2026, 1, 3), 3),
            art("v4", utc(2026, 1, 4), 4000),
        ]

    def test_pinned_and_floor_survive_zero_counts(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["v4", "v3", "v1"])
        self.assertEqual(names(plan.prune), ["v2"])
        self.assertEqual(plan.reclaimed_bytes, 20)
        self.assertEqual(plan.reasons[-1], ("v1", ("pinned",)))

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["v4", "v1"])
        self.assertEqual(plan.reclaimed_bytes, 23)

    def test_zero_floor_keeps_only_pinned(self) -> None:
        plan = plan_retention(self.items, only())
        self.assertEqual(names(plan.keep), ["v1"])
        self.assertEqual(plan.reclaimed_bytes, 4023)

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], RetentionPolicy()), RetentionPlan((), (), (), 0)
        )

    def test_ties_and_input_order_are_deterministic(self) -> None:
        items = [art("b", utc(2026, 1, 1)), art("a", utc(2026, 1, 1))]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(plan, plan_retention(reversed(items), RetentionPolicy()))


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            art("pin", utc(2026, 1, 1), 5, pinned=True),
            art("old", utc(2026, 1, 2), 7),
            art("new", utc(2026, 1, 3), 9),
        ]
        self.policy = RetentionPolicy()
        self.plan = plan_retention(self.items, self.policy)

    def assert_unsafe(self, **changes: object) -> None:
        bad = dataclasses.replace(self.plan, **changes)
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, self.items, self.policy)

    def test_valid_plan_passes(self) -> None:
        verify_plan(self.plan, self.items, self.policy)

    def test_pruning_pinned_or_latest_fails(self) -> None:
        pin, old, new = self.items
        self.assert_unsafe(keep=(new,), prune=(old, pin), reclaimed_bytes=12)
        self.assert_unsafe(keep=(pin,), prune=(new, old), reclaimed_bytes=16)

    def test_altered_pin_flag_fails(self) -> None:
        pin, old, new = self.items
        unpinned = dataclasses.replace(pin, pinned=False)
        self.assert_unsafe(keep=(new,), prune=(old, unpinned), reclaimed_bytes=12)

    def test_missing_or_repeated_artifact_fails(self) -> None:
        self.assert_unsafe(prune=(), reclaimed_bytes=0)
        self.assert_unsafe(prune=self.plan.prune * 2, reclaimed_bytes=14)

    def test_wrong_byte_total_fails(self) -> None:
        self.assert_unsafe(reclaimed_bytes=8)


class TestErrors(unittest.TestCase):
    def test_naive_timestamp(self) -> None:
        with self.assertRaises(RetentionError):
            art("a", datetime(2026, 1, 1))

    def test_bad_artifact_fields(self) -> None:
        when = utc(2026, 1, 1)
        bad = [
            ("", when, 1, False),
            ("a", "2026-01-01", 1, False),
            ("a", when, -1, False),
            ("a", when, 1.5, False),
            ("a", when, 1, "yes"),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(RetentionError):
                Artifact(*args)  # type: ignore[arg-type]

    def test_bad_policy_counts(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            for value in (-1, True, 1.0):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(RetentionError):
                        RetentionPolicy(**{field: value})  # type: ignore[arg-type]

    def test_duplicate_names(self) -> None:
        items = [art("a", utc(2026, 1, 1)), art("a", utc(2026, 1, 2))]
        with self.assertRaises(RetentionError):
            plan_retention(items, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
