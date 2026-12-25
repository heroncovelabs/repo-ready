import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_164 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", at(2026, 3, 1, 10, 5)),
            art("h10b", at(2026, 3, 1, 10, 45)),
            art("h11", at(2026, 3, 1, 11, 15)),
            art("h12", at(2026, 3, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h12", "h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a"])

    def test_gfs_combines_periods(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [art(f"d{i:03d}", start + timedelta(days=i)) for i in range(120)]
        policy = RetentionPolicy(daily=7, weekly=4, monthly=3, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        self.assertEqual(names(plan.keep)[:7], [f"d{i:03d}" for i in range(119, 112, -1)])
        self.assertEqual(plan.reasons["d119"], ("daily", "weekly", "monthly"))
        weekly = [name for name, why in plan.reasons.items() if "weekly" in why]
        monthly = [name for name, why in plan.reasons.items() if "monthly" in why]
        self.assertEqual(len(weekly), 4)
        self.assertEqual(len(monthly), 3)
        self.assertEqual(len(plan.keep) + len(plan.prune), 120)

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 3, 1) + timedelta(hours=7 * i)) for i in range(30)]
        policy = RetentionPolicy(hourly=2, daily=3, weekly=2, keep_latest=1)
        self.assertEqual(
            plan_retention(artifacts, policy),
            plan_retention(list(reversed(artifacts)), policy),
        )

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        artifacts = [
            art("utc-late", at(2026, 3, 1, 22, 0)),
            # 2026-03-02 01:30+05:00 is 2026-03-01 20:30 UTC: same UTC day as utc-late.
            art("offset", at(2026, 3, 2, 1, 30, tz=plus_five)),
            art("prev-day", at(2026, 2, 28, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["utc-late", "prev-day"])
        self.assertEqual(names(plan.prune), ["offset"])

    def test_equal_instants_in_different_zones_share_a_bucket(self) -> None:
        minus_eight = timezone(timedelta(hours=-8))
        artifacts = [
            art("pst", at(2026, 3, 1, 4, 0, tz=minus_eight)),
            art("utc", at(2026, 3, 1, 12, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["utc"])
        self.assertEqual(names(plan.prune), ["pst"])

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact(name="naive", created_at=datetime(2026, 3, 1), size_bytes=1)


class TestBucketBoundaries(unittest.TestCase):
    def assert_split(self, older: datetime, newer: datetime, policy: RetentionPolicy) -> None:
        plan = plan_retention([art("older", older), art("newer", newer)], policy)
        self.assertEqual(names(plan.keep), ["newer", "older"])

    def test_hour_boundary(self) -> None:
        self.assert_split(at(2026, 3, 1, 10, 59, 59), at(2026, 3, 1, 11, 0, 0), RetentionPolicy(hourly=2, keep_latest=0))

    def test_day_boundary(self) -> None:
        self.assert_split(at(2026, 3, 1, 23, 59, 59), at(2026, 3, 2, 0, 0, 0), RetentionPolicy(daily=2, keep_latest=0))

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        # 2026-03-01 is a Sunday and 2026-03-02 is a Monday.
        self.assert_split(at(2026, 3, 1, 23, 59, 59), at(2026, 3, 2, 0, 0, 0), RetentionPolicy(weekly=2, keep_latest=0))

    def test_same_iso_week_collapses(self) -> None:
        plan = plan_retention(
            [art("mon", at(2026, 3, 2, 0, 0)), art("sun", at(2026, 3, 8, 23, 59))],
            RetentionPolicy(weekly=2, keep_latest=0),
        )
        self.assertEqual(names(plan.keep), ["sun"])
        self.assertEqual(names(plan.prune), ["mon"])

    def test_iso_week_spanning_new_year(self) -> None:
        # 2026-12-31 (Thursday) and 2027-01-01 (Friday) both fall in ISO week 2026-W53.
        plan = plan_retention(
            [art("dec31", at(2026, 12, 31, 12)), art("jan1", at(2027, 1, 1, 12))],
            RetentionPolicy(weekly=2, keep_latest=0),
        )
        self.assertEqual(names(plan.keep), ["jan1"])

    def test_month_boundary(self) -> None:
        self.assert_split(at(2026, 1, 31, 23, 59, 59), at(2026, 2, 1, 0, 0, 0), RetentionPolicy(monthly=2, keep_latest=0))


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.artifacts = [art(f"b{i}", at(2026, 3, 1) + timedelta(days=i), size=10 * (i + 1)) for i in range(6)]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b5", "b4"])
        self.assertEqual(plan.reasons["b5"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b5", "b4"}))

    def test_default_policy_keeps_newest_artifact(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["b5"])

    def test_pinned_artifact_survives_zero_counts(self) -> None:
        artifacts = self.artifacts + [art("release", at(2025, 1, 1), size=999, pinned=True)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["release"])
        self.assertEqual(plan.reasons["release"], ("pinned",))
        self.assertNotIn("release", names(plan.prune))

    def test_pinned_overrides_bucket_loser(self) -> None:
        artifacts = [
            art("older", at(2026, 3, 1, 10, 5), pinned=True),
            art("newer", at(2026, 3, 1, 10, 50)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["newer", "older"])
        self.assertEqual(plan.prune, ())

    def test_no_protected_artifact_is_pruned(self) -> None:
        artifacts = [
            art(f"x{i}", at(2026, 1, 1) + timedelta(hours=5 * i), pinned=i % 7 == 0) for i in range(200)
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=2, weekly=1, keep_latest=4))
        pruned = set(names(plan.prune))
        self.assertTrue(pruned)
        self.assertFalse(any(a.pinned for a in plan.prune))
        self.assertFalse(pruned & plan.protected)
        expected = {a.name for a in artifacts if a.pinned} | {f"x{i}" for i in range(196, 200)}
        self.assertEqual(plan.protected, expected)

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("pinned", at(2026, 3, 1), pinned=True)
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = art("latest", at(2026, 3, 1))
        with self.assertRaises(ValueError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"latest"})))

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([self.artifacts[0], self.artifacts[0]], RetentionPolicy())
        with self.assertRaises(ValueError):
            art("neg", at(2026, 3, 1), size=-1)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("a", at(2026, 3, 1, 9), size=1_000),
            art("b", at(2026, 3, 1, 10), size=2_500),
            art("c", at(2026, 3, 1, 11), size=4_000, pinned=True),
            art("d", at(2026, 3, 1, 12), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["b", "a"])
        self.assertEqual(plan.reclaimed_bytes, 3_500)

    def test_nothing_reclaimed_when_everything_is_kept(self) -> None:
        artifacts = [art(f"k{i}", at(2026, 3, 1, i), size=50) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=10))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
