import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_m23_d10 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def at(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


def policy(**counts: int) -> RetentionPolicy:
    """A policy with no safety floor unless one is given."""
    return RetentionPolicy(**{"keep_latest": 0, **counts})


class TestTiers(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        items = [
            art("a", at(2026, 3, 1, 10, 0, 0)),
            art("b", at(2026, 3, 1, 10, 59, 59)),
            art("c", at(2026, 3, 1, 11, 0, 0)),
        ]
        plan = plan_retention(items, policy(hourly=2))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a"])

    def test_day_boundary(self) -> None:
        items = [
            art("a", at(2026, 3, 1, 0, 0)),
            art("b", at(2026, 3, 1, 23, 59, 59)),
            art("c", at(2026, 3, 2, 0, 0)),
        ]
        plan = plan_retention(items, policy(daily=5))
        self.assertEqual(names(plan.keep), ["c", "b"])

    def test_iso_week_spans_new_year(self) -> None:
        items = [
            art("sun", at(2026, 12, 27, 23, 59)),
            art("thu", at(2026, 12, 31, 12, 0)),
            art("fri", at(2027, 1, 1, 12, 0)),
            art("mon", at(2027, 1, 4, 0, 0)),
        ]
        plan = plan_retention(items, policy(weekly=3))
        self.assertEqual(names(plan.keep), ["mon", "fri", "sun"])
        self.assertEqual(names(plan.prune), ["thu"])

    def test_month_boundary_and_empty_buckets_are_skipped(self) -> None:
        items = [
            art("old", at(2025, 6, 15)),
            art("jan", at(2026, 1, 31, 23, 59, 59)),
            art("feb", at(2026, 2, 1)),
        ]
        plan = plan_retention(items, policy(monthly=3))
        self.assertEqual(names(plan.keep), ["feb", "jan", "old"])
        plan = plan_retention(items, policy(monthly=1))
        self.assertEqual(names(plan.keep), ["feb"])

    def test_tiers_combine_and_report_reasons(self) -> None:
        items = [
            art("a", at(2026, 1, 10)),
            art("b", at(2026, 2, 10)),
            art("c", at(2026, 2, 11)),
        ]
        plan = plan_retention(
            items, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=2)
        )
        self.assertEqual(
            plan.reasons,
            (
                ("c", ("latest", "hourly", "daily", "weekly", "monthly")),
                ("a", ("monthly",)),
            ),
        )
        self.assertEqual(names(plan.prune), ["b"])

    def test_non_utc_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        items = [
            # 2026-02-28 23:30 UTC, despite the local date being 1 March.
            art("local", datetime(2026, 3, 1, 1, 30, tzinfo=plus_two)),
            art("utc", at(2026, 2, 28, 23, 0)),
        ]
        plan = plan_retention(items, policy(daily=2))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [art(n, at(2026, 1, d)) for d, n in enumerate("abcd", start=1)]

    def test_floor_applies_when_counts_are_zero(self) -> None:
        plan = plan_retention(self.items, policy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["d", "c"])
        self.assertEqual(plan.reasons, (("d", ("latest",)), ("c", ("latest",))))

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(self.items, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["d"])

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention(self.items, policy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_pinned_is_kept_with_all_counts_zero(self) -> None:
        items = self.items + [art("pin", at(2020, 1, 1), pinned=True)]
        plan = plan_retention(items, policy())
        self.assertEqual(names(plan.keep), ["pin"])
        self.assertEqual(plan.reasons, (("pin", ("pinned",)),))
        self.assertEqual(names(plan.prune), ["d", "c", "b", "a"])

    def test_equal_timestamps_rank_by_name(self) -> None:
        items = [art("b", at(2026, 1, 1)), art("a", at(2026, 1, 1))]
        plan = plan_retention(items, RetentionPolicy(daily=1))
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(plan, plan_retention(items[::-1], RetentionPolicy(daily=1)))


class TestBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self) -> None:
        items = [
            art("a", at(2026, 1, 1), 100),
            art("b", at(2026, 1, 2), 250),
            art("p", at(2026, 1, 3), 1000, pinned=True),
            art("z", at(2026, 1, 4), 7),
        ]
        plan = plan_retention(iter(items), RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 350)

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], RetentionPolicy()), RetentionPlan((), (), (), 0)
        )


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.old = art("old", at(2026, 1, 1), 5, pinned=True)
        self.mid = art("mid", at(2026, 1, 2), 6)
        self.new = art("new", at(2026, 1, 3), 7)
        self.items = [self.old, self.mid, self.new]
        self.policy = RetentionPolicy()
        self.plan = plan_retention(self.items, self.policy)

    def assert_unsafe(self, message: str, **changes: object) -> None:
        bad = dataclasses.replace(self.plan, **changes)
        with self.assertRaisesRegex(RetentionSafetyError, message):
            verify_plan(bad, self.items, self.policy)

    def test_valid_plan(self) -> None:
        verify_plan(self.plan, self.items, self.policy)

    def test_pinned_in_prune(self) -> None:
        self.assert_unsafe(
            "deletion: old", keep=(self.new,), prune=(self.mid, self.old)
        )

    def test_floor_in_prune(self) -> None:
        self.assert_unsafe(
            "deletion: new", keep=(self.old,), prune=(self.new, self.mid)
        )

    def test_missing_artifact(self) -> None:
        self.assert_unsafe("does not match the artifacts", prune=())

    def test_wrong_bytes(self) -> None:
        self.assert_unsafe("reclaimed_bytes", reclaimed_bytes=99)


class TestValidation(unittest.TestCase):
    def test_naive_timestamp(self) -> None:
        with self.assertRaisesRegex(RetentionError, "timezone-aware"):
            art("a", datetime(2026, 1, 1))

    def test_bad_artifact_values(self) -> None:
        for args in (("", at(2026, 1, 1), 1), ("a", at(2026, 1, 1), -1)):
            with self.assertRaises(RetentionError):
                Artifact(*args)
        with self.assertRaises(RetentionError):
            Artifact("a", at(2026, 1, 1), 1, pinned="no")  # type: ignore[arg-type]

    def test_bad_policy_values(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            for value in (-1, 1.5, True):
                with self.assertRaisesRegex(RetentionError, field):
                    RetentionPolicy(**{field: value})  # type: ignore[arg-type]

    def test_duplicate_names(self) -> None:
        items = [art("a", at(2026, 1, 1)), art("a", at(2026, 1, 2))]
        with self.assertRaisesRegex(RetentionError, "duplicate artifact name: a"):
            plan_retention(items, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
