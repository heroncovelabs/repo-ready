import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_052 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {artifact.name for artifact in artifacts}


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10-a", at(2026, 3, 1, 10, 5)),
            art("h10-b", at(2026, 3, 1, 10, 50)),
            art("h11", at(2026, 3, 1, 11, 0)),
            art("h12", at(2026, 3, 1, 12, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"h12", "h11"})
        self.assertEqual(names(plan.prune), {"h10-a", "h10-b"})
        self.assertEqual(plan.reasons["h11"], ("hourly",))

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("before-midnight", at(2026, 3, 1, 23, 59, 59)),
            art("at-midnight", at(2026, 3, 2, 0, 0, 0)),
            art("same-day", at(2026, 3, 2, 0, 0, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"same-day", "before-midnight"})
        self.assertEqual(names(plan.prune), {"at-midnight"})

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2026-03-01 is a Sunday; 2026-03-02 starts a new ISO week.
        artifacts = [
            art("sat", at(2026, 2, 28, 12)),
            art("sun", at(2026, 3, 1, 12)),
            art("mon", at(2026, 3, 2, 12)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            art("jan-end", at(2026, 1, 31, 23, 59)),
            art("feb-start", at(2026, 2, 1, 0, 0)),
            art("feb-mid", at(2026, 2, 15)),
            art("mar", at(2026, 3, 10)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mar", "feb-mid"})
        self.assertEqual(names(plan.prune), {"jan-end", "feb-start"})

    def test_tiers_combine_and_record_all_reasons(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [art(f"d{i:02d}", start + timedelta(days=i)) for i in range(60)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=7, weekly=4, monthly=3, keep_latest=0))
        newest = "d59"
        self.assertEqual(plan.reasons[newest], ("daily", "weekly", "monthly"))
        daily = {n for n, why in plan.reasons.items() if "daily" in why}
        self.assertEqual(daily, {f"d{i:02d}" for i in range(53, 60)})
        monthly = {n for n, why in plan.reasons.items() if "monthly" in why}
        # Newest artifact of March, February and January 2026.
        self.assertEqual(monthly, {"d59", "d58", "d30"})
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"a{i}", at(2026, 3, 1) + timedelta(hours=7 * i)) for i in range(20)]
        policy = RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=1)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward.keep, backward.keep)
        self.assertEqual(forward.prune, backward.prune)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_buckets(self) -> None:
        plus_five = timezone(timedelta(hours=5))
        # Local 2026-03-02 02:00+05:00 is 2026-03-01 21:00 UTC: same UTC day as "utc".
        artifacts = [
            art("utc", at(2026, 3, 1, 22, 0)),
            art("offset", at(2026, 3, 2, 2, 0, tz=plus_five)),
            art("next-day", at(2026, 3, 2, 1, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"next-day", "utc"})
        self.assertEqual(names(plan.prune), {"offset"})
        self.assertEqual(plan.keep[0].name, "next-day")

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact(name="naive", created_at=datetime(2026, 3, 1), size_bytes=1)


class TestSafety(unittest.TestCase):
    def setUp(self) -> None:
        start = at(2026, 3, 1)
        self.artifacts = [
            art(f"b{i}", start + timedelta(hours=i), size=10 * (i + 1), pinned=(i == 0)) for i in range(6)
        ]

    def test_zero_counts_still_keep_pinned_and_latest_floor(self) -> None:
        plan = plan_retention(self.artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b0", "b4", "b5"})
        self.assertEqual(plan.reasons["b0"], ("pinned",))
        self.assertEqual(plan.reasons["b5"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b0", "b4", "b5"}))

    def test_default_floor_keeps_newest_artifact(self) -> None:
        artifacts = [art("old", at(2026, 1, 1)), art("new", at(2026, 2, 1))]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), {"new"})

    def test_pinned_overrides_tier_pruning(self) -> None:
        artifacts = [
            art("pinned-old", at(2026, 3, 1, 10, 1), pinned=True),
            art("newer-same-hour", at(2026, 3, 1, 10, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"pinned-old", "newer-same-hour"})
        self.assertEqual(plan.prune, ())

    def test_pinned_artifact_is_never_pruned(self) -> None:
        for count in range(4):
            policy = RetentionPolicy(hourly=count, daily=count, weekly=count, monthly=count, keep_latest=0)
            plan = plan_retention(self.artifacts, policy)
            self.assertNotIn("b0", names(plan.prune))

    def test_verify_rejects_plan_deleting_protected_artifacts(self) -> None:
        policy = RetentionPolicy(keep_latest=1)
        pinned, latest = self.artifacts[0], self.artifacts[-1]
        middle = tuple(self.artifacts[1:-1])
        for doomed in (pinned, latest):
            bad = RetentionPlan(
                keep=tuple(a for a in self.artifacts if a is not doomed),
                prune=(doomed,),
            )
            with self.assertRaises(RetentionSafetyError):
                verify_plan(bad, self.artifacts, policy)
        ok = RetentionPlan(keep=(pinned, latest), prune=middle)
        verify_plan(ok, self.artifacts, policy)

    def test_verify_rejects_unclassified_artifacts(self) -> None:
        bad = RetentionPlan(keep=tuple(self.artifacts[:2]), prune=())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(bad, self.artifacts, RetentionPolicy(keep_latest=0))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([art("dup", at(2026, 1, 1)), art("dup", at(2026, 1, 2))], RetentionPolicy())


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        start = at(2026, 3, 1)
        artifacts = [art(f"b{i}", start + timedelta(hours=i), size=10 * (i + 1), pinned=(i == 0)) for i in range(6)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        # Pruned: b1..b3 with sizes 20, 30, 40.
        self.assertEqual(plan.reclaimed_bytes, 90)
        self.assertEqual(plan.kept_bytes, 10 + 50 + 60)

    def test_nothing_reclaimed_when_everything_kept(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 3, 1, i), size=1_000) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=5))
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.prune, ())

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
