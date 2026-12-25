import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_164 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestPolicyCounts(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", at(2024, 5, 1, 12, 45)),
            art("b", at(2024, 5, 1, 12, 10)),
            art("c", at(2024, 5, 1, 11, 30)),
            art("d", at(2024, 5, 1, 10, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a", "c"])
        self.assertEqual(names(plan.prune), ["b", "d"])
        self.assertEqual(plan.reasons, {"a": ("hourly",), "c": ("hourly",)})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = at(2024, 3, 31, 23)
        # One artifact every 6 hours back to late December 2023.
        artifacts = [art(f"h{i}", start - timedelta(hours=6 * i)) for i in range(400)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(plan.reasons["h0"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["h1"], ("hourly",))
        # Daily: newest per day for 31 Mar, 30 Mar, 29 Mar.
        self.assertEqual(plan.reasons["h4"], ("daily",))
        self.assertEqual(plan.reasons["h8"], ("daily",))
        monthly = [a.created_at for a in plan.keep if "monthly" in plan.reasons[a.name]]
        self.assertEqual(monthly, [at(2024, 3, 31, 23), at(2024, 2, 29, 23), at(2024, 1, 31, 23)])
        weekly = [a.created_at for a in plan.keep if "weekly" in plan.reasons[a.name]]
        self.assertEqual(weekly, [at(2024, 3, 31, 23), at(2024, 3, 24, 23)])
        self.assertEqual(len(plan.keep), 7)
        self.assertEqual(len(plan.keep) + len(plan.prune), 400)

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"x{i}", at(2024, 1, 1) + timedelta(hours=7 * i)) for i in range(30)]
        policy = RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(reversed(artifacts), policy)
        self.assertEqual(forward, backward)

    def test_invalid_policy_and_artifacts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([art("a", at(2024, 1, 1), size=-5)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention([art("a", at(2024, 1, 1)), art("a", at(2024, 1, 2))], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2024, 1, 1, 12))], RetentionPolicy())

    def test_offsets_normalised_to_utc_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2024-01-01 01:30+02:00 is 2023-12-31 23:30 UTC: same UTC day as "late".
            art("shifted", at(2024, 1, 1, 1, 30, tz=plus_two)),
            art("late", at(2023, 12, 31, 22, 0)),
            art("early", at(2023, 12, 30, 9, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5, monthly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["shifted", "early"])
        self.assertEqual(names(plan.prune), ["late"])
        # Only December 2023 exists in UTC, so a single monthly bucket is used.
        self.assertEqual(plan.reasons["shifted"], ("daily", "monthly"))


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [art("on", at(2024, 6, 1, 11, 0, 0)), art("before", at(2024, 6, 1, 10, 59, 59))]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["on", "before"])

    def test_day_boundary(self) -> None:
        artifacts = [art("midnight", at(2024, 6, 2, 0, 0)), art("eod", at(2024, 6, 1, 23, 59, 59))]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight", "eod"])

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            art("monday", at(2024, 6, 3, 0, 0)),
            art("sunday", at(2024, 6, 2, 23, 59)),
            art("saturday", at(2024, 6, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["monday", "sunday"])
        self.assertEqual(names(plan.prune), ["saturday"])

    def test_iso_week_spanning_new_year_is_one_bucket(self) -> None:
        # 2024-12-30 and 2025-01-02 are both in ISO week 2025-W01.
        artifacts = [art("jan", at(2025, 1, 2)), art("dec", at(2024, 12, 30))]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("mar1", at(2024, 3, 1, 0, 0)),
            art("feb29", at(2024, 2, 29, 23, 59, 59)),
            art("feb1", at(2024, 2, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar1", "feb29"])

    def test_count_limits_number_of_buckets(self) -> None:
        artifacts = [art(f"d{i}", at(2024, 1, 10) - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["d0", "d1", "d2"])
        self.assertEqual(names(plan.prune), ["d3", "d4"])


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [art(f"b{i}", at(2024, 1, 20) - timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_pinned_kept_even_with_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("release", at(2023, 6, 1), size=999, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons, {"release": ("pinned",)})
        self.assertIn("release", plan.protected)

    def test_pinned_overrides_prune_decision(self) -> None:
        artifacts = [
            art("new", at(2024, 1, 1, 12)),
            art("old-pinned", at(2024, 1, 1, 8), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old-pinned"])
        self.assertEqual(plan.prune, ())

    def test_latest_floor_with_zero_counts(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b0", "b1"])
        self.assertEqual(plan.protected, frozenset({"b0", "b1"}))
        self.assertTrue(all(plan.reasons[name] == ("latest",) for name in ("b0", "b1")))

    def test_default_policy_keeps_newest_artifact(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b0"])

    def test_no_protected_artifact_in_prune_set(self) -> None:
        artifacts = self.artifacts + [art("pin", at(2023, 1, 1), pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=3))
        pruned = set(names(plan.prune))
        self.assertFalse(pruned & plan.protected)
        self.assertFalse(any(artifact.pinned for artifact in plan.prune))

    def test_verify_plan_rejects_tampered_plan(self) -> None:
        pinned = art("pin", at(2024, 1, 1), pinned=True)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        floor = art("floor", at(2024, 1, 2))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(floor,), protected=frozenset({"floor"})))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2024, 1, 3), size=1_000),
            art("drop1", at(2024, 1, 2), size=250),
            art("drop2", at(2024, 1, 1), size=750),
            art("pinned", at(2023, 12, 1), size=5_000, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["drop1", "drop2"])
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art(f"a{i}", at(2024, 1, 1 + i), size=1 << 20) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=5))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
