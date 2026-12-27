import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_129 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    find_protection_violations,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 10) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size)


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour_bucket(self) -> None:
        artifacts = [
            art("h12a", datetime(2024, 3, 15, 12, 5, tzinfo=UTC)),
            art("h12b", datetime(2024, 3, 15, 12, 50, tzinfo=UTC)),
            art("h11", datetime(2024, 3, 15, 11, 30, tzinfo=UTC)),
            art("h10", datetime(2024, 3, 15, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2))
        self.assertEqual(plan.keep, ("h11", "h12b"))
        self.assertEqual(plan.prune, ("h10", "h12a"))

    def test_tiers_combine_and_reasons_are_recorded(self) -> None:
        artifacts = [
            art("d3", datetime(2024, 3, 3, 9, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 2, 9, tzinfo=UTC)),
            art("d1", datetime(2024, 3, 1, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, monthly=1))
        self.assertEqual(plan.keep, ("d3",))
        self.assertEqual(plan.reasons["d3"], ("daily", "monthly"))
        self.assertEqual(plan.prune, ("d1", "d2"))

    def test_weekly_and_monthly_tiers(self) -> None:
        artifacts = [
            art("w2", datetime(2024, 3, 11, 8, tzinfo=UTC)),  # ISO week 10 (Mon)
            art("w1", datetime(2024, 3, 4, 8, tzinfo=UTC)),  # ISO week 9
            art("m_feb", datetime(2024, 2, 28, 8, tzinfo=UTC)),
            art("m_jan", datetime(2024, 1, 30, 8, tzinfo=UTC)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, monthly=2))
        self.assertEqual(plan.keep, ("m_feb", "w1", "w2"))
        self.assertEqual(plan.prune, ("m_jan",))

    def test_empty_input_yields_empty_plan(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestSafetyFloorAndPins(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [
            art(f"a{i}", BASE - timedelta(days=i * 40), size=100) for i in range(5)
        ]

    def test_zero_counts_prune_everything_unprotected(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(plan.keep, ())
        self.assertEqual(len(plan.prune), 5)

    def test_min_latest_floor_kept_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(min_latest=2))
        self.assertEqual(plan.keep, ("a0", "a1"))
        self.assertEqual(plan.reasons["a0"], ("latest",))

    def test_min_latest_larger_than_population(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(min_latest=99))
        self.assertEqual(len(plan.keep), 5)
        self.assertEqual(plan.prune, ())

    def test_pinned_artifact_kept_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(), pinned={"a4"})
        self.assertEqual(plan.keep, ("a4",))
        self.assertEqual(plan.reasons["a4"], ("pinned",))

    def test_pinned_overrides_count_limits(self) -> None:
        plan = plan_retention(
            self.artifacts, RetentionPolicy(monthly=1), pinned={"a3"}
        )
        self.assertIn("a3", plan.keep)
        self.assertNotIn("a3", plan.prune)
        self.assertIn("pinned", plan.reasons["a3"])

    def test_pinned_unknown_name_is_ignored(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(), pinned={"ghost"})
        self.assertNotIn("ghost", plan.keep)
        self.assertEqual(len(plan.prune), 5)

    def test_no_pinned_or_floor_artifact_is_ever_pruned(self) -> None:
        plan = plan_retention(
            self.artifacts, RetentionPolicy(min_latest=1), pinned={"a2", "a4"}
        )
        for name in ("a0", "a2", "a4"):
            self.assertNotIn(name, plan.prune)

    def test_violation_checker_flags_pinned_prune(self) -> None:
        bad = RetentionPlan(keep=(), prune=("a2",), reclaimed_bytes=100, kept_bytes=0)
        self.assertEqual(
            find_protection_violations(bad, self.artifacts, RetentionPolicy(), {"a2"}),
            ["a2"],
        )

    def test_violation_checker_flags_floor_prune(self) -> None:
        bad = RetentionPlan(keep=(), prune=("a0",), reclaimed_bytes=100, kept_bytes=0)
        self.assertEqual(
            find_protection_violations(
                bad, self.artifacts, RetentionPolicy(min_latest=1), set()
            ),
            ["a0"],
        )

    def test_violation_checker_passes_clean_plan(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(min_latest=1), {"a4"})
        self.assertEqual(
            find_protection_violations(
                plan, self.artifacts, RetentionPolicy(min_latest=1), {"a4"}
            ),
            [],
        )

    def test_safety_error_type_is_runtime_error(self) -> None:
        self.assertTrue(issubclass(RetentionSafetyError, RuntimeError))


class TestTimezonesAndBuckets(unittest.TestCase):
    def test_aware_non_utc_timestamp_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        a = Artifact("x", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two))
        self.assertEqual(a.created_at, datetime(2024, 3, 15, 1, 30, tzinfo=UTC) - timedelta(hours=2))
        self.assertEqual(a.created_at.utcoffset(), timedelta(0))

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("x", datetime(2024, 3, 15, 12, 0))

    def test_day_bucket_uses_utc_midnight_boundary(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 02:30 local at +02:00 is 00:30 UTC on the 15th, a different UTC day
        # from 23:30 UTC on the 14th, even though the local date is the 15th.
        late_14 = art("utc14_2330", datetime(2024, 3, 14, 23, 30, tzinfo=UTC))
        local_15 = art("local15_0030", datetime(2024, 3, 15, 2, 30, tzinfo=plus_two))
        plan = plan_retention([late_14, local_15], RetentionPolicy(daily=2))
        self.assertEqual(plan.keep, ("local15_0030", "utc14_2330"))
        plan1 = plan_retention([late_14, local_15], RetentionPolicy(daily=1))
        self.assertEqual(plan1.keep, ("local15_0030",))

    def test_hour_boundary_is_inclusive_of_hour_start(self) -> None:
        at_1259 = art("h12", datetime(2024, 3, 15, 12, 59, 59, tzinfo=UTC))
        at_1300 = art("h13", datetime(2024, 3, 15, 13, 0, tzinfo=UTC))
        plan = plan_retention([at_1259, at_1300], RetentionPolicy(hourly=2))
        self.assertEqual(plan.keep, ("h12", "h13"))
        plan1 = plan_retention([at_1259, at_1300], RetentionPolicy(hourly=1))
        self.assertEqual(plan1.keep, ("h13",))

    def test_week_boundary_is_monday_iso(self) -> None:
        sunday = art("sun", datetime(2024, 3, 10, 23, 59, tzinfo=UTC))  # ISO week 10
        monday = art("mon", datetime(2024, 3, 11, 0, 0, tzinfo=UTC))  # ISO week 11
        plan = plan_retention([sunday, monday], RetentionPolicy(weekly=1))
        self.assertEqual(plan.keep, ("mon",))
        plan2 = plan_retention([sunday, monday], RetentionPolicy(weekly=2))
        self.assertEqual(plan2.keep, ("mon", "sun"))

    def test_month_boundary_and_year_rollover(self) -> None:
        dec = art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC))
        jan = art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC))
        plan = plan_retention([dec, jan], RetentionPolicy(monthly=2))
        self.assertEqual(plan.keep, ("dec", "jan"))
        plan1 = plan_retention([dec, jan], RetentionPolicy(monthly=1))
        self.assertEqual(plan1.keep, ("jan",))

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())

    def test_negative_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", BASE, size=1000),
            art("p1", BASE - timedelta(days=10), size=250),
            art("p2", BASE - timedelta(days=20), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 1000)
        self.assertEqual(plan.kept_bytes, 1000)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self) -> None:
        artifacts = [art("a", BASE, size=5), art("b", BASE - timedelta(days=1), size=7)]
        plan = plan_retention(artifacts, RetentionPolicy(min_latest=2))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.kept_bytes, 12)

    def test_pinned_bytes_not_reclaimed(self) -> None:
        artifacts = [
            art("new", BASE, size=10),
            art("old_pinned", BASE - timedelta(days=90), size=500),
            art("old", BASE - timedelta(days=91), size=300),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(min_latest=1), pinned={"old_pinned"})
        self.assertEqual(plan.prune, ("old",))
        self.assertEqual(plan.reclaimed_bytes, 300)

    def test_reclaimed_plus_kept_equals_total(self) -> None:
        artifacts = [art(f"x{i}", BASE - timedelta(hours=i * 7), size=i + 1) for i in range(20)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=2))
        total = sum(a.size_bytes for a in artifacts)
        self.assertEqual(plan.reclaimed_bytes + plan.kept_bytes, total)

    def test_zero_size_artifact_reclaims_nothing(self) -> None:
        plan = plan_retention([art("z", BASE, size=0), art("y", BASE - timedelta(days=5), size=0)],
                              RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("neg", BASE, size=-1)


if __name__ == "__main__":
    unittest.main()
