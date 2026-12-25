import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_016 import plan_retention

UTC = timezone.utc


def art(name, when, size=10, pinned=None):
    item = {"name": name, "created_at": when, "size_bytes": size}
    if pinned is not None:
        item["pinned"] = pinned
    return item


BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


class TestRetentionPlanner(unittest.TestCase):
    def test_zero_counts_keep_only_latest_floor(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i), size=5) for i in range(6)]
        plan = plan_retention(arts, min_latest=2)
        self.assertEqual(plan["keep"], ["a0", "a1"])
        self.assertEqual(plan["prune"], ["a2", "a3", "a4", "a5"])
        self.assertEqual(plan["reasons"], {"a0": ["latest"], "a1": ["latest"]})
        self.assertEqual(plan["kept_bytes"], 10)
        self.assertEqual(plan["reclaimed_bytes"], 20)

    def test_default_floor_is_three(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], ["a0", "a1", "a2"])
        self.assertEqual(plan["prune"], ["a3", "a4"])

    def test_floor_larger_than_input_keeps_everything(self):
        arts = [art("a", BASE), art("b", BASE - timedelta(hours=1))]
        plan = plan_retention(arts, min_latest=10)
        self.assertEqual(plan["keep"], ["a", "b"])
        self.assertEqual(plan["prune"], [])
        self.assertEqual(plan["reclaimed_bytes"], 0)

    def test_empty_input(self):
        self.assertEqual(
            plan_retention([]),
            {"keep": [], "prune": [], "reasons": {}, "kept_bytes": 0, "reclaimed_bytes": 0},
        )

    def test_hourly_keeps_newest_per_hour_bucket(self):
        arts = [
            art("h12a", datetime(2024, 3, 15, 12, 50, tzinfo=UTC)),
            art("h12b", datetime(2024, 3, 15, 12, 10, tzinfo=UTC)),
            art("h11", datetime(2024, 3, 15, 11, 59, tzinfo=UTC)),
            art("h10", datetime(2024, 3, 15, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, hourly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["h12a", "h11"])
        self.assertEqual(plan["prune"], ["h12b", "h10"])
        self.assertEqual(plan["reasons"]["h11"], ["hourly"])

    def test_daily_bucket_boundary_at_utc_midnight(self):
        arts = [
            art("d15", datetime(2024, 3, 15, 0, 0, tzinfo=UTC)),
            art("d14late", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC)),
            art("d14early", datetime(2024, 3, 14, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=2, min_latest=0)
        self.assertEqual(plan["keep"], ["d15", "d14late"])
        self.assertEqual(plan["prune"], ["d14early"])

    def test_weekly_uses_iso_week(self):
        # 2024-03-10 (Sunday) and 2024-03-11 (Monday) are in different ISO weeks.
        arts = [
            art("mon", datetime(2024, 3, 11, 8, 0, tzinfo=UTC)),
            art("sun", datetime(2024, 3, 10, 20, 0, tzinfo=UTC)),
            art("sun-early", datetime(2024, 3, 10, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, weekly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["mon", "sun"])
        self.assertEqual(plan["prune"], ["sun-early"])

    def test_monthly_bucket_boundary(self):
        arts = [
            art("mar", datetime(2024, 3, 31, 23, 0, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 29, 23, 0, tzinfo=UTC)),
            art("feb-early", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, monthly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["mar", "feb"])
        self.assertEqual(plan["prune"], ["feb-early", "jan"])

    def test_timezone_aware_non_utc_is_normalized(self):
        plus_two = timezone(timedelta(hours=2))
        # 2024-03-15 01:30 at UTC+2 is 2024-03-14 23:30 UTC, the previous UTC day.
        arts = [
            art("local", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two)),
            art("utc-day15", datetime(2024, 3, 15, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["utc-day15"])
        self.assertEqual(plan["prune"], ["local"])

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2024, 1, 1))])

    def test_pinned_artifacts_always_kept(self):
        arts = [
            art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), size=7, pinned=True),
            art("new", BASE, size=3),
            art("old", datetime(2021, 1, 1, tzinfo=UTC), size=4),
        ]
        plan = plan_retention(arts, min_latest=1)
        self.assertEqual(plan["keep"], ["new", "old-pinned"])
        self.assertEqual(plan["reasons"]["old-pinned"], ["pinned"])
        self.assertEqual(plan["prune"], ["old"])
        self.assertEqual(plan["reclaimed_bytes"], 4)
        self.assertEqual(plan["kept_bytes"], 10)

    def test_pinned_reason_combined_with_bucket(self):
        arts = [art("p", BASE, pinned=True), art("q", BASE - timedelta(hours=2))]
        plan = plan_retention(arts, hourly=1, min_latest=0)
        self.assertEqual(plan["reasons"]["p"], ["hourly", "pinned"])
        self.assertEqual(plan["prune"], ["q"])

    def test_bytes_reclaimed_sums_pruned_sizes(self):
        arts = [
            art("a", BASE, size=100),
            art("b", BASE - timedelta(days=1), size=200),
            art("c", BASE - timedelta(days=2), size=400),
        ]
        plan = plan_retention(arts, min_latest=1, daily=0)
        self.assertEqual(plan["kept_bytes"], 100)
        self.assertEqual(plan["reclaimed_bytes"], 600)
        self.assertEqual(plan["kept_bytes"] + plan["reclaimed_bytes"], 700)

    def test_no_pinned_or_latest_artifact_is_pruned(self):
        arts = [art(f"n{i}", BASE - timedelta(hours=i), pinned=(i % 4 == 0)) for i in range(20)]
        plan = plan_retention(arts, hourly=0, daily=0, weekly=0, monthly=0, min_latest=2)
        self.assertEqual(set(plan["keep"]) | set(plan["prune"]), {a["name"] for a in arts})
        for a in arts:
            if a["pinned"] or a["name"] in ("n0", "n1"):
                self.assertIn(a["name"], plan["keep"])

    def test_input_order_does_not_matter(self):
        arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(4)]
        forward = plan_retention(arts, daily=2, min_latest=1)
        backward = plan_retention(list(reversed(arts)), daily=2, min_latest=1)
        self.assertEqual(forward, backward)

    def test_rejects_bad_artifact_collection(self):
        with self.assertRaises(TypeError):
            plan_retention("nope")
        with self.assertRaises(TypeError):
            plan_retention({"name": "x"})
        with self.assertRaises(TypeError):
            plan_retention([42])

    def test_rejects_bad_fields(self):
        with self.assertRaises(ValueError):
            plan_retention([{"created_at": BASE, "size_bytes": 1}])
        with self.assertRaises(ValueError):
            plan_retention([art("  ", BASE)])
        with self.assertRaises(TypeError):
            plan_retention([art("x", "2024-01-01")])
        with self.assertRaises(ValueError):
            plan_retention([art("x", BASE, size=-1)])
        with self.assertRaises(TypeError):
            plan_retention([art("x", BASE, size=1.5)])
        with self.assertRaises(TypeError):
            plan_retention([art("x", BASE, pinned="yes")])
        with self.assertRaises(ValueError):
            plan_retention([art("x", BASE), art("x", BASE)])

    def test_rejects_bad_counts(self):
        with self.assertRaises(ValueError):
            plan_retention([], hourly=-1)
        with self.assertRaises(TypeError):
            plan_retention([], daily=True)
        with self.assertRaises(TypeError):
            plan_retention([], min_latest=2.0)


if __name__ == "__main__":
    unittest.main()
