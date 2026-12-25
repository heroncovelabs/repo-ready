import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_152 import (
    Artifact,
    KeptArtifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)


def art(name: str, *when: int, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name, datetime(*when, tzinfo=timezone.utc), size, pinned)


def kept(plan: RetentionPlan) -> list[str]:
    return [k.artifact.name for k in plan.keep]


def pruned(plan: RetentionPlan) -> list[str]:
    return [a.name for a in plan.prune]


class TestTiers(unittest.TestCase):
    def test_hourly_boundary(self) -> None:
        items = [
            art("a", 2025, 3, 1, 9, 59, 59),
            art("b", 2025, 3, 1, 10, 0, 0),
            art("c", 2025, 3, 1, 10, 59, 59),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(kept(plan), ["c", "a"])
        self.assertEqual(pruned(plan), ["b"])

    def test_daily_boundary(self) -> None:
        items = [
            art("a", 2025, 3, 1, 0, 0),
            art("b", 2025, 3, 1, 23, 59, 59),
            art("c", 2025, 3, 2, 0, 0),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(kept(plan), ["c", "b"])

    def test_weekly_uses_iso_weeks_across_years(self) -> None:
        items = [
            art("sun-w52", 2024, 12, 29),
            art("mon-w01", 2024, 12, 30),
            art("sun-w01", 2025, 1, 5),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(kept(plan), ["sun-w01", "sun-w52"])

    def test_monthly_counts_non_empty_buckets(self) -> None:
        items = [
            art("old", 2024, 1, 31),
            art("jan", 2025, 1, 31, 23, 59),
            art("apr-early", 2025, 4, 1),
            art("apr-late", 2025, 4, 30),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(kept(plan), ["apr-late", "jan"])

    def test_reasons_are_combined_in_order(self) -> None:
        item = art("a", 2025, 1, 1, pinned=True)
        plan = plan_retention([item], RetentionPolicy(1, 1, 1, 1, 1))
        self.assertEqual(
            plan.keep,
            (
                KeptArtifact(
                    item,
                    ("pinned", "latest", "hourly", "daily", "weekly", "monthly"),
                ),
            ),
        )

    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:00+02:00 on 2 March is 23:00 UTC on 1 March.
        offset = Artifact("offset", datetime(2025, 3, 2, 1, tzinfo=plus_two), 1)
        items = [offset, art("utc", 2025, 3, 1, 12)]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(kept(plan), ["offset"])
        self.assertEqual(pruned(plan), ["utc"])


class TestProtection(unittest.TestCase):
    def test_pins_and_floor_survive_zero_counts(self) -> None:
        items = [
            art("pin", 2020, 1, 1, pinned=True, size=1),
            art("old", 2025, 1, 1, size=100),
            art("mid", 2025, 1, 2, size=20),
            art("new", 2025, 1, 3, size=3),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(kept(plan), ["new", "mid", "pin"])
        self.assertEqual(pruned(plan), ["old"])
        self.assertEqual(plan.reclaimed_bytes, 100)

    def test_default_policy_keeps_newest(self) -> None:
        items = [art("a", 2025, 1, 1, size=5), art("b", 2025, 1, 2)]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(kept(plan), ["b"])
        self.assertEqual(plan.reclaimed_bytes, 5)

    def test_all_zero_prunes_unpinned(self) -> None:
        items = [art("a", 2025, 1, 1, size=5), art("b", 2025, 1, 2, size=7)]
        plan = plan_retention(items, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.reclaimed_bytes, 12)

    def test_floor_larger_than_input(self) -> None:
        plan = plan_retention([art("a", 2025, 1, 1)], RetentionPolicy(min_latest=9))
        self.assertEqual((kept(plan), plan.reclaimed_bytes), (["a"], 0))

    def test_empty_input(self) -> None:
        self.assertEqual(plan_retention([], RetentionPolicy()), RetentionPlan((), (), 0))

    def test_ties_break_by_name_regardless_of_input_order(self) -> None:
        items = [art("b", 2025, 1, 1), art("a", 2025, 1, 1)]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(kept(plan), ["a"])
        self.assertEqual(plan, plan_retention(reversed(items), RetentionPolicy()))


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.pin = art("pin", 2024, 1, 1, pinned=True)
        self.new = art("new", 2025, 1, 1)
        self.items = [self.pin, self.new]

    def assert_unsafe(self, plan: RetentionPlan, message: str) -> None:
        with self.assertRaisesRegex(RetentionSafetyError, message):
            verify_plan(plan, self.items, RetentionPolicy())

    def test_pruned_pin_is_rejected(self) -> None:
        plan = RetentionPlan((KeptArtifact(self.new, ("latest",)),), (self.pin,), 10)
        self.assert_unsafe(plan, "protected artifacts: pin")

    def test_pruned_floor_is_rejected(self) -> None:
        plan = RetentionPlan((KeptArtifact(self.pin, ("pinned",)),), (self.new,), 10)
        self.assert_unsafe(plan, "protected artifacts: new")

    def test_missing_artifact_is_rejected(self) -> None:
        plan = RetentionPlan((KeptArtifact(self.new, ("latest",)),), (), 0)
        self.assert_unsafe(plan, "exactly once")

    def test_wrong_byte_total_is_rejected(self) -> None:
        good = plan_retention(self.items, RetentionPolicy())
        self.assert_unsafe(RetentionPlan(good.keep, good.prune, 1), "reclaimed_bytes")


class TestValidation(unittest.TestCase):
    def test_bad_artifacts(self) -> None:
        now = datetime(2025, 1, 1, tzinfo=timezone.utc)
        cases = [
            ("", now, 1, False),
            ("a", datetime(2025, 1, 1), 1, False),
            ("a", "2025-01-01", 1, False),
            ("a", datetime.min.replace(tzinfo=timezone(timedelta(hours=1))), 1, False),
            ("a", now, -1, False),
            ("a", now, True, False),
            ("a", now, 1, "no"),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(RetentionError):
                Artifact(*args)  # type: ignore[arg-type]

    def test_bad_policy(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            for value in (-1, 1.5, True):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(RetentionError, field):
                        RetentionPolicy(**{field: value})  # type: ignore[arg-type]

    def test_duplicate_names(self) -> None:
        items = [art("a", 2025, 1, 1), art("a", 2025, 1, 2)]
        with self.assertRaisesRegex(RetentionError, "duplicate artifact name: a"):
            plan_retention(items, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
