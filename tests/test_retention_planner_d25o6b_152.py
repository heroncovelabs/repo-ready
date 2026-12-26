import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6b_152 import plan_retention

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=10, pinned=None):
    item = {"name": name, "created_at": when, "size_bytes": size}
    if pinned is not None:
        item["pinned"] = pinned
    return item


class TestRetentionPlanner(unittest.TestCase):
    def test_min_latest_floor_kept_with_zero_counts(self):
        arts = [
            art("a", BASE - timedelta(days=3)),
            art("b", BASE - timedelta(days=2)),
            art("c", BASE - timedelta(days=1)),
        ]
        plan = plan_retention(arts, min_latest=2)
        self.assertEqual(plan["keep"], ["c", "b"])
        self.assertEqual(plan["prune"], ["a"])

    def test_default_floor_keeps_only_newest(self):
        arts = [art("old", BASE - timedelta(days=1)), art("new", BASE)]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], ["new"])
        self.assertEqual(plan["prune"], ["old"])

    def test_zero_floor_and_zero_counts_prune_everything(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(hours=1))]
        plan = plan_retention(arts, min_latest=0)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["a", "b"])
        self.assertEqual(plan["reclaimed_bytes"], 20)
        self.assertEqual(plan["kept_bytes"], 0)

    def test_pinned_artifacts_always_kept(self):
        arts = [
            art("pin-old", BASE - timedelta(days=400), size=7, pinned=True),
            art("new", BASE, size=5),
            art("old", BASE - timedelta(days=5), size=3),
        ]
        plan = plan_retention(arts, min_latest=0)
        self.assertEqual(plan["keep"], ["pin-old"])
        self.assertEqual(plan["prune"], ["new", "old"])
        self.assertEqual(plan["kept_bytes"], 7)
        self.assertEqual(plan["reclaimed_bytes"], 8)

    def test_pinned_defaults_to_false(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        plan = plan_retention(arts, min_latest=1)
        self.assertEqual(plan["prune"], ["b"])

    def test_pinned_must_be_boolean(self):
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, pinned="yes")])

    def test_hourly_bucket_keeps_newest_per_hour(self):
        arts = [
            art("h10a", datetime(2024, 3, 15, 10, 5, tzinfo=UTC)),
            art("h10b", datetime(2024, 3, 15, 10, 50, tzinfo=UTC)),
            art("h09", datetime(2024, 3, 15, 9, 30, tzinfo=UTC)),
            art("h08", datetime(2024, 3, 15, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, hourly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["h10b", "h09"])
        self.assertEqual(plan["prune"], ["h10a", "h08"])

    def test_daily_bucket_boundary_at_utc_midnight(self):
        arts = [
            art("d15", datetime(2024, 3, 15, 0, 0, tzinfo=UTC)),
            art("d14late", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC)),
            art("d14early", datetime(2024, 3, 14, 0, 0, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=2, min_latest=0)
        self.assertEqual(plan["keep"], ["d15", "d14late"])
        self.assertEqual(plan["prune"], ["d14early"])

    def test_weekly_bucket_uses_iso_weeks(self):
        # 2024-03-10 (Sunday) belongs to ISO week 10; 2024-03-11 starts week 11.
        arts = [
            art("w11", datetime(2024, 3, 11, 1, 0, tzinfo=UTC)),
            art("w10b", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
            art("w10a", datetime(2024, 3, 10, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, weekly=1, min_latest=0)
        self.assertEqual(plan["keep"], ["w11"])
        plan = plan_retention(arts, weekly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["w11", "w10b"])
        self.assertEqual(plan["prune"], ["w10a"])

    def test_monthly_bucket_across_year_boundary(self):
        arts = [
            art("jan", datetime(2024, 1, 31, 23, 0, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, monthly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["feb", "jan"])
        self.assertEqual(plan["prune"], ["dec"])

    def test_non_utc_timestamps_are_normalised(self):
        tz_plus2 = timezone(timedelta(hours=2))
        # 2024-03-15 01:30 at +02:00 is 2024-03-14 23:30 UTC (previous day).
        arts = [
            art("local", datetime(2024, 3, 15, 1, 30, tzinfo=tz_plus2)),
            art("utc-day15", datetime(2024, 3, 15, 0, 10, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=2, min_latest=0)
        self.assertEqual(plan["keep"], ["utc-day15", "local"])
        plan = plan_retention(arts, daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["utc-day15"])

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))])

    def test_reclaimed_bytes_and_no_pinned_pruned(self):
        arts = [
            art("p", BASE - timedelta(days=30), size=100, pinned=True),
            art("a", BASE, size=1),
            art("b", BASE - timedelta(days=1), size=20),
            art("c", BASE - timedelta(days=2), size=300),
        ]
        plan = plan_retention(arts, daily=1, min_latest=1)
        self.assertEqual(plan["keep"], ["a", "p"])
        self.assertEqual(plan["prune"], ["b", "c"])
        self.assertEqual(plan["reclaimed_bytes"], 320)
        self.assertEqual(plan["kept_bytes"], 101)
        self.assertFalse(set(plan["prune"]) & {"p"})

    def test_pinned_and_floor_never_pruned_across_policies(self):
        arts = [
            art("p-old", BASE - timedelta(days=90), size=1, pinned=True),
            art("a", BASE, size=2),
            art("b", BASE - timedelta(hours=3), size=4),
            art("c", BASE - timedelta(days=9), size=8),
            art("d", BASE - timedelta(days=40), size=16, pinned=True),
        ]
        pinned = {"p-old", "d"}
        for policy in (
            {"min_latest": 1},
            {"min_latest": 0, "hourly": 0, "daily": 0, "weekly": 0, "monthly": 0},
            {"min_latest": 2, "hourly": 1, "daily": 1, "weekly": 1, "monthly": 1},
            {"min_latest": 3, "daily": 5, "monthly": 5},
        ):
            with self.subTest(policy=policy):
                plan = plan_retention(arts, **policy)
                self.assertFalse(set(plan["prune"]) & pinned)
                self.assertTrue(pinned <= set(plan["keep"]))
                self.assertEqual(plan["keep"][: policy["min_latest"]], ["a", "b", "c"][: policy["min_latest"]])
                self.assertEqual(
                    plan["reclaimed_bytes"] + plan["kept_bytes"],
                    sum(item["size_bytes"] for item in arts),
                )

    def test_empty_input(self):
        plan = plan_retention([], hourly=3, min_latest=2)
        self.assertEqual(plan, {"keep": [], "prune": [], "kept_bytes": 0, "reclaimed_bytes": 0})

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)])

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("  ", BASE)])

    def test_negative_or_bool_size_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, size=-1)])
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, size=True)])

    def test_negative_or_bool_count_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([], daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([], monthly=True)
        with self.assertRaises(ValueError):
            plan_retention([], min_latest=-2)

    def test_non_mapping_artifact_rejected(self):
        with self.assertRaises(TypeError):
            plan_retention(["not-a-mapping"])
        with self.assertRaises(TypeError):
            plan_retention("abc")


if __name__ == "__main__":
    unittest.main()
