import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_028 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, *args: int, size: int = 100, pinned: bool = False, tz: timezone = UTC) -> Artifact:
    return Artifact(name, datetime(*args, tzinfo=tz), size, pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", 2026, 3, 1, 10, 5),
            art("b", 2026, 3, 1, 10, 55),
            art("c", 2026, 3, 1, 11, 0),
            art("d", 2026, 3, 1, 9, 59),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["c", "b"])
        self.assertEqual(names(plan.prune), ["a", "d"])
        self.assertEqual(plan.reasons, {"c": ("hourly",), "b": ("hourly",)})

    def test_daily_bucket_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("before", 2026, 3, 1, 23, 59, 59),
            art("after", 2026, 3, 2, 0, 0, 0),
            art("early", 2026, 3, 1, 0, 0, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["early"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-03-01 is a Sunday and 2026-03-02 a Monday: different ISO weeks.
        artifacts = [
            art("sun", 2026, 3, 1, 12),
            art("mon", 2026, 3, 2, 12),
            art("sat", 2026, 2, 28, 12),
            art("old", 2026, 2, 20, 12),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat", "old"])

    def test_iso_week_spans_year_boundary(self) -> None:
        # 2025-12-29 and 2026-01-01 both fall in ISO week 2026-W01.
        artifacts = [art("dec", 2025, 12, 29), art("jan", 2026, 1, 1)]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan"])
        self.assertEqual(names(plan.prune), ["dec"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        artifacts = [
            art("jan-end", 2026, 1, 31, 23, 59),
            art("feb-start", 2026, 2, 1),
            art("feb-mid", 2026, 2, 15),
            art("dec", 2025, 12, 10),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["feb-mid", "jan-end"])
        self.assertEqual(names(plan.prune), ["feb-start", "dec"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = datetime(2026, 3, 10, 12, tzinfo=UTC)
        artifacts = [Artifact(f"b{i:02d}", start - timedelta(hours=6 * i), 10) for i in range(20)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=1, monthly=1, keep_latest=1)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["b00"], ("latest", "hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["b01"], ("hourly",))
        self.assertEqual(plan.reasons["b03"], ("daily",))
        self.assertEqual(plan.reasons["b07"], ("daily",))
        self.assertEqual(names(plan.keep), ["b00", "b01", "b03", "b07"])
        self.assertEqual(len(plan.prune), 16)

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"x{i}", 2026, 3, 1 + i) for i in range(5)]
        policy = RetentionPolicy(daily=2, keep_latest=0)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(artifacts[::-1], policy))


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_buckets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("local", 2026, 3, 2, 1, 30, tz=plus_two),
            art("utc", 2026, 3, 1, 22, 0),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_naive_timestamp_is_rejected(self) -> None:
        artifacts = [Artifact("naive", datetime(2026, 3, 1), 1)]
        with self.assertRaisesRegex(ValueError, "naive"):
            plan_retention(artifacts, RetentionPolicy())


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art("new", 2026, 3, 5, size=10),
            art("mid", 2026, 3, 4, size=20),
            art("old", 2026, 3, 3, size=40, pinned=True),
            art("oldest", 2026, 3, 2, size=80),
        ]

    def test_safety_floor_and_pins_survive_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.keep), ["new", "old"])
        self.assertEqual(names(plan.prune), ["mid", "oldest"])
        self.assertEqual(plan.protected, frozenset({"new", "old"}))
        self.assertEqual(plan.reasons, {"new": ("latest",), "old": ("pinned",)})

    def test_pinned_kept_even_without_any_retention(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["old"])
        self.assertNotIn("old", names(plan.prune))

    def test_pinned_override_outside_tier_window(self) -> None:
        artifacts = [*self.artifacts, art("ancient", 2020, 1, 1, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertIn("ancient", names(plan.keep))
        self.assertEqual(plan.reasons["ancient"], ("pinned",))

    def test_safety_floor_larger_than_inventory_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        pinned = art("p", 2026, 3, 1, pinned=True)
        floor = art("f", 2026, 3, 2)
        with self.assertRaisesRegex(ValueError, "'p'"):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset()))
        with self.assertRaisesRegex(ValueError, "'f'"):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), reasons={}, protected=frozenset({"f"})))
        with self.assertRaisesRegex(ValueError, "missing"):
            verify_plan(RetentionPlan(keep=(), prune=(), reasons={}, protected=frozenset({"f"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("a", 2026, 3, 5, size=1_000),
            art("b", 2026, 3, 4, size=2_500),
            art("c", 2026, 3, 3, size=4_000, pinned=True),
            art("d", 2026, 3, 2, size=0),
            art("e", 2026, 3, 1, size=7),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["b", "d", "e"])
        self.assertEqual(plan.reclaimed_bytes, 2_507)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "daily"):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plan_retention([art("a", 2026, 3, 1), art("a", 2026, 3, 2)], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "negative"):
            plan_retention([art("a", 2026, 3, 1, size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
