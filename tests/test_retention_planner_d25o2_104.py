import random
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_104 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", datetime(2024, 1, 1))

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            art("a", at(2024, 1, 1), size=-1)

    def test_negative_policy_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", at(2024, 1, 1)), art("a", at(2024, 1, 2))], RetentionPolicy())


class TestTimezones(unittest.TestCase):
    def test_timestamps_normalized_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifact = art("a", at(2024, 1, 1, 1, 30, tz=plus_two))
        self.assertEqual(artifact.created_at, at(2023, 12, 31, 23, 30))
        self.assertEqual(artifact.created_at.tzinfo, UTC)

    def test_daily_buckets_use_utc_dates(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # Both are on 2024-01-01 local time, but on different UTC days.
        early = art("early", at(2024, 1, 1, 1, 0, tz=plus_two))
        late = art("late", at(2024, 1, 1, 3, 0, tz=plus_two))
        plan = plan_retention([early, late], RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["late", "early"])

    def test_equivalent_instants_in_other_zones_share_bucket(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        a = art("a", at(2024, 3, 10, 12, 0))
        b = art("b", at(2024, 3, 10, 6, 30, tz=minus_five))  # 11:30 UTC
        plan = plan_retention([a, b], RetentionPolicy(hourly=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a", "b"])
        plan = plan_retention([a, b], RetentionPolicy(daily=5, keep_latest=0))
        self.assertEqual(names(plan.keep), ["a"])


class TestBucketBoundaries(unittest.TestCase):
    def test_hour_boundary(self) -> None:
        artifacts = [
            art("h0", at(2024, 1, 1, 10, 59, 59)),
            art("h1", at(2024, 1, 1, 11, 0, 0)),
            art("h1b", at(2024, 1, 1, 11, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["h1b", "h0"])
        self.assertEqual(names(plan.prune), ["h1"])

    def test_day_boundary_at_midnight(self) -> None:
        artifacts = [
            art("before", at(2024, 1, 1, 23, 59, 59)),
            art("midnight", at(2024, 1, 2, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight"])
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["midnight", "before"])

    def test_iso_week_boundary_sunday_to_monday(self) -> None:
        artifacts = [
            art("sun", at(2024, 1, 7, 23, 0)),  # ISO week 1
            art("mon", at(2024, 1, 8, 1, 0)),  # ISO week 2
            art("tue", at(2024, 1, 9, 1, 0)),  # ISO week 2
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["tue", "sun"])
        self.assertEqual(names(plan.prune), ["mon"])

    def test_iso_week_spanning_year_end(self) -> None:
        # 2024-12-30 and 2025-01-01 both belong to ISO week 1 of 2025.
        artifacts = [art("dec", at(2024, 12, 30)), art("jan", at(2025, 1, 1))]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["jan"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("jan", at(2024, 1, 31, 23, 59)),
            art("feb1", at(2024, 2, 1, 0, 0)),
            art("feb29", at(2024, 2, 29, 12, 0)),
            art("mar", at(2024, 3, 1, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), ["mar", "feb29"])
        self.assertEqual(names(plan.prune), ["feb1", "jan"])

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = at(2024, 1, 1)
        artifacts = [art(f"a{i:03d}", start + timedelta(hours=6 * i)) for i in range(200)]
        policy = RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=2, keep_latest=0)
        plan = plan_retention(artifacts, policy)
        # Newest artifact is a199 at Monday 2024-02-19 18:00 UTC.
        self.assertEqual(plan.reasons["a199"], ("hourly", "daily", "weekly", "monthly"))
        self.assertEqual(plan.reasons["a198"], ("hourly",))
        self.assertEqual(plan.reasons["a197"], ("hourly",))
        self.assertEqual(plan.reasons["a195"], ("daily", "weekly"))  # Sunday 2024-02-18 18:00
        self.assertEqual(plan.reasons["a191"], ("daily",))  # 2024-02-17 18:00
        self.assertEqual(plan.reasons["a123"], ("monthly",))  # 2024-01-31 18:00
        self.assertEqual(names(plan.keep), ["a199", "a198", "a197", "a195", "a191", "a123"])
        self.assertEqual(len(plan.keep) + len(plan.prune), 200)

    def test_result_independent_of_input_order(self) -> None:
        start = at(2024, 5, 1)
        artifacts = [art(f"a{i}", start + timedelta(hours=5 * i)) for i in range(50)]
        policy = RetentionPolicy(hourly=4, daily=3, weekly=2, monthly=1)
        expected = plan_retention(artifacts, policy)
        shuffled = list(artifacts)
        random.Random(7).shuffle(shuffled)
        self.assertEqual(plan_retention(shuffled, policy), expected)


class TestProtection(unittest.TestCase):
    def setUp(self) -> None:
        start = at(2024, 1, 1)
        self.artifacts = [art(f"a{i}", start + timedelta(days=i), size=100 + i) for i in range(10)]

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=3))
        self.assertEqual(names(plan.keep), ["a9", "a8", "a7"])
        self.assertEqual(plan.reasons["a9"], ("latest",))

    def test_default_floor_keeps_newest(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a9"])

    def test_pinned_kept_with_zero_counts_and_floor(self) -> None:
        artifacts = list(self.artifacts)
        artifacts[2] = art("a2", artifacts[2].created_at, size=102, pinned=True)
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), ["a2"])
        self.assertEqual(plan.reasons["a2"], ("pinned",))
        self.assertIn("a2", plan.protected_names)

    def test_pinned_overrides_tier_pruning(self) -> None:
        artifacts = [
            art("old-pinned", at(2024, 1, 1, 9, 0), pinned=True),
            art("new", at(2024, 1, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old-pinned"])
        self.assertEqual(plan.prune, ())

    def test_floor_larger_than_inventory_keeps_everything(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=50))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_no_protected_artifact_pruned_across_policies(self) -> None:
        rng = random.Random(3)
        start = at(2024, 1, 1)
        for _ in range(30):
            artifacts = [
                art(f"x{i}", start + timedelta(minutes=rng.randrange(0, 90 * 24 * 60)),
                    pinned=rng.random() < 0.1)
                for i in range(40)
            ]
            policy = RetentionPolicy(*(rng.randrange(0, 4) for _ in range(5)))
            plan = plan_retention(artifacts, policy)
            pruned = set(names(plan.prune))
            self.assertFalse(pruned & plan.protected_names)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertEqual(set(names(plan.keep)) | pruned, {a.name for a in artifacts})

    def test_verify_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", at(2024, 1, 1), pinned=True)
        plan = RetentionPlan(keep=(), prune=(pinned,), reasons={})
        with self.assertRaises(ValueError):
            plan.verify()

    def test_verify_rejects_pruned_latest_artifact(self) -> None:
        latest = art("l", at(2024, 1, 1))
        plan = RetentionPlan(keep=(), prune=(latest,), reasons={"l": ("latest",)})
        with self.assertRaises(ValueError):
            plan.verify()


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        artifacts = [
            art("a", at(2024, 1, 1), size=1_000),
            art("b", at(2024, 1, 2), size=2_500, pinned=True),
            art("c", at(2024, 1, 3), size=4_000),
            art("d", at(2024, 1, 4), size=8_000),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), ["c", "a"])
        self.assertEqual(plan.reclaimed_bytes, 5_000)
        self.assertEqual(plan.to_dict()["reclaimed_bytes"], 5_000)

    def test_empty_inventory(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_to_dict_shape(self) -> None:
        artifacts = [art("a", at(2024, 1, 1), size=7), art("b", at(2024, 1, 2), size=9)]
        self.assertEqual(
            plan_retention(artifacts, RetentionPolicy()).to_dict(),
            {"keep": ["b"], "prune": ["a"], "reasons": {"b": ["latest"]}, "reclaimed_bytes": 7},
        )


if __name__ == "__main__":
    unittest.main()
