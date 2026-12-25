import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_322 import (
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


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", at(2026, 5, 1, 10, 5)),
            art("h10b", at(2026, 5, 1, 10, 50)),
            art("h11", at(2026, 5, 1, 11, 0)),
            art("h09", at(2026, 5, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2))
        self.assertEqual(names(plan.keep), {"h11", "h10b"})
        self.assertEqual(names(plan.prune), {"h10a", "h09"})
        self.assertIn("hourly", plan.reasons["h10b"])

    def test_combined_tiers(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [art(f"d{i:03d}", start + timedelta(days=i)) for i in range(90)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=7, weekly=4, monthly=3))
        kept = names(plan.keep)
        for i in range(83, 90):
            self.assertIn(f"d{i:03d}", kept)
        # Newest of January (Jan 31) and February (Feb 28) are monthly keeps.
        self.assertIn("d030", kept)
        self.assertIn("d058", kept)
        self.assertEqual(len(plan.keep) + len(plan.prune), 90)
        self.assertLessEqual(len(kept), 7 + 4 + 3)

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 2, 1) + timedelta(hours=7 * i)) for i in range(30)]
        policy = RetentionPolicy(hourly=3, daily=2, weekly=2)
        self.assertEqual(plan_retention(artifacts, policy), plan_retention(reversed(artifacts), policy))


class TestBucketBoundaries(unittest.TestCase):
    def test_day_boundary_at_midnight_utc(self) -> None:
        artifacts = [
            art("before", at(2026, 3, 10, 23, 59, 59)),
            art("after", at(2026, 3, 11, 0, 0, 0)),
            art("older", at(2026, 3, 10, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), {"after", "before"})
        self.assertEqual(names(plan.prune), {"older"})

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        # 2026-03-08 is a Sunday; 2026-03-09 is the following Monday.
        artifacts = [
            art("mon", at(2026, 3, 9, 0, 0)),
            art("sun", at(2026, 3, 8, 23, 59)),
            art("sat", at(2026, 3, 7, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_month_boundary(self) -> None:
        artifacts = [
            art("mar1", at(2026, 3, 1, 0, 0)),
            art("feb28", at(2026, 2, 28, 23, 59)),
            art("feb1", at(2026, 2, 1, 0, 0)),
            art("jan31", at(2026, 1, 31, 23, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), {"mar1", "feb28"})
        self.assertEqual(names(plan.prune), {"feb1", "jan31"})


class TestTimezones(unittest.TestCase):
    def test_offsets_are_bucketed_in_utc(self) -> None:
        plus5 = timezone(timedelta(hours=5))
        # 02:00+05:00 on Mar 1 is 21:00 UTC on Feb 28, so it shares February's bucket.
        artifacts = [
            art("offset", at(2026, 3, 1, 2, 0, tz=plus5)),
            art("feb_utc", at(2026, 2, 28, 20, 0)),
            art("jan", at(2026, 1, 15)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), {"offset", "jan"})
        self.assertEqual(names(plan.prune), {"feb_utc"})

    def test_equal_instants_in_different_offsets_share_hour(self) -> None:
        minus3 = timezone(timedelta(hours=-3))
        artifacts = [
            art("utc", at(2026, 4, 1, 12, 10)),
            art("local", at(2026, 4, 1, 9, 20, tz=minus3)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5))
        self.assertEqual(names(plan.keep), {"local"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact(name="naive", created_at=datetime(2026, 1, 1), size_bytes=1)


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor_and_pins(self) -> None:
        artifacts = [
            art("new", at(2026, 6, 3)),
            art("mid", at(2026, 6, 2)),
            art("pinned_old", at(2025, 1, 1), pinned=True),
            art("old", at(2026, 6, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"new", "mid", "pinned_old"})
        self.assertEqual(names(plan.prune), {"old"})
        self.assertEqual(plan.protected, frozenset({"new", "mid"}))
        self.assertEqual(plan.reasons["pinned_old"], ("pinned",))
        self.assertEqual(plan.reasons["new"], ("latest",))

    def test_default_floor_keeps_newest(self) -> None:
        artifacts = [art("a", at(2026, 1, 1)), art("b", at(2026, 1, 2))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"b"})

    def test_pinned_overrides_tier_pruning(self) -> None:
        artifacts = [
            art("h1", at(2026, 5, 1, 10, 50)),
            art("h1_pinned", at(2026, 5, 1, 10, 5), pinned=True),
            art("h0", at(2026, 5, 1, 9, 0), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1))
        self.assertEqual(names(plan.keep), {"h1", "h1_pinned", "h0"})
        self.assertEqual(plan.prune, ())

    def test_no_pinned_or_protected_artifact_is_pruned(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            art(f"a{i:03d}", start + timedelta(hours=5 * i), pinned=i % 17 == 0) for i in range(200)
        ]
        for policy in (RetentionPolicy(), RetentionPolicy(hourly=3, daily=2, keep_latest=4)):
            plan = plan_retention(artifacts, policy)
            for artifact in plan.prune:
                self.assertFalse(artifact.pinned)
                self.assertNotIn(artifact.name, plan.protected)

    def test_verify_plan_rejects_unsafe_plan(self) -> None:
        pinned = art("p", at(2026, 1, 1), pinned=True)
        latest = art("l", at(2026, 1, 2))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        with self.assertRaises(RetentionSafetyError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"})))

    def test_invalid_policy_and_duplicates(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=0)
        with self.assertRaises(ValueError):
            plan_retention([art("x", at(2026, 1, 1)), art("x", at(2026, 1, 2))], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 7, 3), size=1_000),
            art("pin", at(2026, 7, 1), size=5_000, pinned=True),
            art("drop1", at(2026, 7, 2), size=250),
            art("drop2", at(2026, 6, 30), size=750),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)
        self.assertEqual(plan.retained_bytes, 6_000)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art(f"d{i}", at(2026, 1, 1 + i), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("bad", at(2026, 1, 1), size=-1)


if __name__ == "__main__":
    unittest.main()
