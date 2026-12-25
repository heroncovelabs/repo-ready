import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_035 import (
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


def names(artifacts: tuple[Artifact, ...]) -> set[str]:
    return {a.name for a in artifacts}


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", at(2026, 3, 1, 10, 5)),
            art("b", at(2026, 3, 1, 10, 50)),
            art("c", at(2026, 3, 1, 11, 0)),
            art("d", at(2026, 3, 1, 9, 59, 59)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"c", "b"})
        self.assertEqual(names(plan.prune), {"a", "d"})
        self.assertEqual(plan.reasons["b"], ("hourly",))

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        artifacts = [
            art("late", at(2026, 3, 1, 23, 59, 59)),
            art("early", at(2026, 3, 2, 0, 0, 0)),
            art("prev", at(2026, 3, 1, 12, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"early", "late"})
        self.assertEqual(names(plan.prune), {"prev"})

    def test_weekly_bucket_boundary_is_iso_monday(self) -> None:
        # 2026-03-01 is a Sunday; 2026-03-02 is the following Monday.
        artifacts = [
            art("sun", at(2026, 3, 1, 23, 0)),
            art("sat", at(2026, 2, 28, 8, 0)),
            art("mon", at(2026, 3, 2, 1, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"mon", "sun"})
        self.assertEqual(names(plan.prune), {"sat"})

    def test_monthly_bucket_boundary(self) -> None:
        artifacts = [
            art("jan-end", at(2026, 1, 31, 23, 59)),
            art("feb-start", at(2026, 2, 1, 0, 0)),
            art("jan-mid", at(2026, 1, 15)),
            art("dec", at(2025, 12, 31)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"feb-start", "jan-end"})
        self.assertEqual(names(plan.prune), {"jan-mid", "dec"})

    def test_tiers_combine_and_record_reasons(self) -> None:
        start = at(2026, 3, 10, 12)
        artifacts = [art(f"h{i}", start - timedelta(hours=i)) for i in range(72)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=3, daily=3, keep_latest=0)
        )
        # Hours 12, 11, 10 on Mar 10, then the newest of Mar 9 and Mar 8.
        self.assertEqual(names(plan.keep), {"h0", "h1", "h2", "h13", "h37"})
        self.assertEqual(plan.reasons["h0"], ("hourly", "daily"))
        self.assertEqual(len(plan.keep) + len(plan.prune), 72)

    def test_keep_and_prune_are_disjoint_and_complete(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [art(f"x{i}", start + timedelta(hours=7 * i)) for i in range(200)]
        plan = plan_retention(
            artifacts, RetentionPolicy(hourly=5, daily=7, weekly=4, monthly=3)
        )
        self.assertFalse(names(plan.keep) & names(plan.prune))
        self.assertEqual(names(plan.keep) | names(plan.prune), {a.name for a in artifacts})


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        artifacts = [
            art("local", at(2026, 3, 2, 1, 30, tz=plus_two)),
            art("utc", at(2026, 3, 1, 22, 0)),
            art("next", at(2026, 3, 2, 0, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
        self.assertEqual(names(plan.keep), {"next", "local"})
        self.assertEqual(names(plan.prune), {"utc"})

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("naive", datetime(2026, 3, 1))], RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_zero_counts_keep_latest_floor(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 3, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), {"b4", "b3"})
        self.assertEqual(plan.reasons["b4"], ("latest",))
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))

    def test_pinned_override_with_zero_counts(self) -> None:
        artifacts = [
            art("old-pinned", at(2020, 1, 1), pinned=True),
            art("new", at(2026, 3, 1)),
            art("mid", at(2024, 6, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
        self.assertEqual(names(plan.keep), {"old-pinned"})
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertNotIn("old-pinned", names(plan.prune))

    def test_pinned_kept_even_when_bucket_taken_by_newer(self) -> None:
        artifacts = [
            art("newer", at(2026, 3, 1, 10, 30)),
            art("pinned", at(2026, 3, 1, 10, 0), pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
        self.assertEqual(names(plan.keep), {"newer", "pinned"})
        self.assertEqual(plan.prune, ())

    def test_verify_plan_rejects_pruned_protected(self) -> None:
        pinned = art("p", at(2026, 3, 1), pinned=True)
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
        latest = art("l", at(2026, 3, 1))
        with self.assertRaises(RuntimeError):
            verify_plan(RetentionPlan(keep=(), prune=(latest,), protected=frozenset({"l"})))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([art("a", at(2026, 1, 1), size=-5)], RetentionPolicy())
        with self.assertRaises(ValueError):
            plan_retention(
                [art("a", at(2026, 1, 1)), art("a", at(2026, 1, 2))], RetentionPolicy()
            )


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("keep", at(2026, 3, 3), size=1_000),
            art("pin", at(2026, 3, 1), size=5_000, pinned=True),
            art("drop1", at(2026, 3, 2), size=300),
            art("drop2", at(2026, 2, 1), size=700),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
        self.assertEqual(names(plan.prune), {"drop1", "drop2"})
        self.assertEqual(plan.reclaimed_bytes, 1_000)

    def test_nothing_reclaimed_when_all_kept(self) -> None:
        artifacts = [art(f"d{i}", at(2026, 3, i + 1), size=10) for i in range(3)]
        plan = plan_retention(artifacts, RetentionPolicy(daily=5))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


if __name__ == "__main__":
    unittest.main()
