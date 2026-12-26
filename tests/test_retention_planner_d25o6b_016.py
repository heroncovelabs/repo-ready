import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_016 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def art(name, when, size=0, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items):
    return [a.name for a in items]


class RetentionPlannerTests(unittest.TestCase):
    def test_empty_input_yields_empty_plan(self):
        plan = plan_retention([], RetentionPolicy(hourly=3))
        self.assertEqual(plan, RetentionPlan(keep=(), prune=()))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_default_policy_keeps_only_latest_one(self):
        arts = [art("a", BASE, 10), art("b", BASE - timedelta(days=1), 20)]
        plan = plan_retention(arts)
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(names(plan.prune), ["b"])
        self.assertEqual(plan.reclaimed_bytes, 20)

    def test_zero_counts_still_keep_latest_n_floor(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i), 1) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), ["a0", "a1", "a2"])
        self.assertEqual(names(plan.prune), ["a3", "a4"])

    def test_min_latest_zero_with_zero_counts_prunes_everything(self):
        arts = [art("a", BASE, 5), art("b", BASE - timedelta(hours=1), 7)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), ["a", "b"])
        self.assertEqual(plan.reclaimed_bytes, 12)

    def test_pinned_artifact_is_never_pruned(self):
        old = art("old", BASE - timedelta(days=400), 100, pinned=True)
        arts = [art("new", BASE, 1), old, art("mid", BASE - timedelta(days=3), 50)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertIn("old", names(plan.keep))
        self.assertNotIn("old", names(plan.prune))
        self.assertEqual(names(plan.prune), ["mid"])
        self.assertEqual(plan.reclaimed_bytes, 50)

    def test_pinned_kept_even_with_zero_counts_and_no_floor(self):
        arts = [art("p", BASE - timedelta(days=9), 3, pinned=True), art("x", BASE, 4)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), ["p"])
        self.assertEqual(names(plan.prune), ["x"])
        self.assertEqual(plan.reclaimed_bytes, 4)

    def test_hourly_keeps_newest_per_recent_hour(self):
        arts = [
            art("h10b", datetime(2026, 12, 1, 10, 45, tzinfo=UTC)),
            art("h10a", datetime(2026, 12, 1, 10, 15, tzinfo=UTC)),
            art("h09", datetime(2026, 12, 1, 9, 30, tzinfo=UTC)),
            art("h08", datetime(2026, 12, 1, 8, 5, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["h10b", "h09"])
        self.assertEqual(names(plan.prune), ["h10a", "h08"])

    def test_hour_boundary_is_utc_hour(self):
        arts = [
            art("x59", datetime(2026, 12, 1, 10, 59, 59, tzinfo=UTC)),
            art("x00", datetime(2026, 12, 1, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["x00", "x59"])

    def test_daily_boundary_at_utc_midnight(self):
        arts = [
            art("d1", datetime(2026, 12, 2, 0, 0, tzinfo=UTC)),
            art("d0", datetime(2026, 12, 1, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["d1", "d0"])
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["d1"])

    def test_weekly_uses_iso_week_boundaries(self):
        # 2026-12-06 is a Sunday, 2026-12-07 is the Monday starting a new ISO week.
        arts = [
            art("mon", datetime(2026, 12, 7, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2026, 12, 6, 23, 59, tzinfo=UTC)),
            art("prev", datetime(2026, 11, 30, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["prev"])

    def test_monthly_boundary_and_year_rollover(self):
        arts = [
            art("jan", datetime(2027, 1, 1, 0, 0, tzinfo=UTC)),
            art("dec", datetime(2026, 12, 31, 23, 59, tzinfo=UTC)),
            art("nov", datetime(2026, 11, 30, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["jan", "dec"])
        self.assertEqual(names(plan.prune), ["nov"])

    def test_timezone_aware_non_utc_is_normalised(self):
        plus_two = timezone(timedelta(hours=2))
        # 2026-12-02 01:00 at UTC+2 is 2026-12-01 23:00 UTC, same UTC day as 12-01.
        arts = [
            art("local", datetime(2026, 12, 2, 1, 0, tzinfo=plus_two)),
            art("utc", datetime(2026, 12, 1, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_naive_timestamp_raises(self):
        with self.assertRaises(ValueError):
            plan_retention([art("n", datetime(2026, 12, 1, 12, 0))])

    def test_duplicate_names_raise(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE - timedelta(hours=1))])

    def test_negative_policy_values_raise(self):
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    plan_retention([art("a", BASE)], RetentionPolicy(**{field: -1}))

    def test_negative_size_raises(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, size=-1)])

    def test_reclaimed_bytes_sums_only_pruned(self):
        arts = [
            art("a", BASE, 100),
            art("b", BASE - timedelta(days=1), 200),
            art("c", BASE - timedelta(days=2), 400, pinned=True),
            art("d", BASE - timedelta(days=3), 800),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.prune), ["b", "d"])
        self.assertEqual(plan.reclaimed_bytes, 1000)

    def test_pinned_and_protected_never_in_prune(self):
        arts = [art(f"a{i}", BASE - timedelta(hours=i * 7), 1, pinned=(i % 4 == 0))
                for i in range(30)]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=5, daily=5, weekly=2, monthly=1, min_latest=2),
            RetentionPolicy(min_latest=0),
        ):
            with self.subTest(policy=policy):
                plan = plan_retention(arts, policy)
                pruned = set(names(plan.prune))
                for a in arts:
                    if a.pinned:
                        self.assertNotIn(a.name, pruned)
                newest = sorted(arts, key=lambda a: a.created_at, reverse=True)
                for a in newest[: policy.min_latest]:
                    self.assertNotIn(a.name, pruned)
                self.assertEqual(
                    sorted(names(plan.keep) + names(plan.prune)),
                    sorted(a.name for a in arts),
                )

    def test_plan_output_is_newest_first(self):
        arts = [art("old", BASE - timedelta(days=5)), art("new", BASE)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(names(plan.keep), ["new", "old"])

    def test_accepts_iterable_and_is_deterministic(self):
        arts = [art("a", BASE, 1), art("b", BASE - timedelta(days=1), 2)]
        first = plan_retention(iter(arts), RetentionPolicy(daily=2, min_latest=0))
        second = plan_retention(list(reversed(arts)), RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
