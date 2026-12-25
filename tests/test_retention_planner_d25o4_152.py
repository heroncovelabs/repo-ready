import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_152 import plan_retention

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=10, pinned=None):
    item = {"name": name, "timestamp": when, "size_bytes": size}
    if pinned is not None:
        item["pinned"] = pinned
    return item


def names(entries):
    return [entry["name"] for entry in entries]


class TestKeepAndPrune(unittest.TestCase):
    def test_empty_input_gives_empty_plan(self):
        plan = plan_retention([], daily=3)
        self.assertEqual(plan, {"keep": [], "prune": [], "kept_bytes": 0, "reclaimed_bytes": 0})

    def test_zero_counts_keep_only_latest_floor(self):
        items = [
            art("a", BASE - timedelta(days=2), size=5),
            art("b", BASE - timedelta(days=1), size=7),
            art("c", BASE, size=11),
        ]
        plan = plan_retention(items)
        self.assertEqual(names(plan["keep"]), ["c"])
        self.assertEqual(plan["keep"][0]["reasons"], ["latest"])
        self.assertEqual(names(plan["prune"]), ["b", "a"])
        self.assertEqual(plan["kept_bytes"], 11)
        self.assertEqual(plan["reclaimed_bytes"], 12)

    def test_keep_latest_zero_with_zero_counts_prunes_everything(self):
        items = [art("a", BASE, size=4), art("b", BASE - timedelta(hours=1), size=6)]
        plan = plan_retention(items, keep_latest=0)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(names(plan["prune"]), ["a", "b"])
        self.assertEqual(plan["reclaimed_bytes"], 10)

    def test_keep_latest_floor_protects_several(self):
        items = [art(f"n{i}", BASE - timedelta(hours=i)) for i in range(5)]
        plan = plan_retention(items, keep_latest=3)
        self.assertEqual(names(plan["keep"]), ["n0", "n1", "n2"])
        self.assertEqual(names(plan["prune"]), ["n3", "n4"])

    def test_keep_latest_larger_than_input_keeps_all(self):
        items = [art("a", BASE), art("b", BASE - timedelta(days=9))]
        plan = plan_retention(items, keep_latest=10)
        self.assertEqual(names(plan["keep"]), ["a", "b"])
        self.assertEqual(plan["prune"], [])

    def test_daily_keeps_newest_per_day(self):
        items = [
            art("d1-early", datetime(2024, 3, 10, 1, tzinfo=UTC)),
            art("d1-late", datetime(2024, 3, 10, 23, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 11, 9, tzinfo=UTC)),
            art("d3", datetime(2024, 3, 12, 9, tzinfo=UTC)),
        ]
        plan = plan_retention(items, daily=2, keep_latest=0)
        self.assertEqual(names(plan["keep"]), ["d3", "d2"])
        self.assertEqual(names(plan["prune"]), ["d1-late", "d1-early"])

    def test_daily_boundary_is_utc_midnight(self):
        items = [
            art("before", datetime(2024, 3, 10, 23, 59, 59, tzinfo=UTC)),
            art("after", datetime(2024, 3, 11, 0, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, daily=2, keep_latest=0)
        self.assertEqual(names(plan["keep"]), ["after", "before"])
        self.assertEqual(plan["prune"], [])

    def test_hourly_boundary_is_top_of_hour(self):
        items = [
            art("h10", datetime(2024, 3, 11, 10, 59, tzinfo=UTC)),
            art("h11", datetime(2024, 3, 11, 11, 0, tzinfo=UTC)),
            art("h09", datetime(2024, 3, 11, 9, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(items, hourly=2, keep_latest=0)
        self.assertEqual(names(plan["keep"]), ["h11", "h10"])
        self.assertEqual(names(plan["prune"]), ["h09"])

    def test_weekly_uses_iso_weeks_starting_monday(self):
        # 2024-03-17 is a Sunday (end of ISO week 11); 2024-03-18 starts week 12.
        items = [
            art("sun", datetime(2024, 3, 17, 23, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 18, 0, 30, tzinfo=UTC)),
            art("prev-sun", datetime(2024, 3, 10, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, weekly=2, keep_latest=0)
        self.assertEqual(names(plan["keep"]), ["mon", "sun"])
        self.assertEqual(names(plan["prune"]), ["prev-sun"])

    def test_monthly_keeps_newest_per_month(self):
        items = [
            art("jan", datetime(2024, 1, 31, 23, 59, tzinfo=UTC)),
            art("feb-a", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("feb-b", datetime(2024, 2, 29, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, monthly=2, keep_latest=0)
        self.assertEqual(names(plan["keep"]), ["feb-b", "jan"])
        self.assertEqual(names(plan["prune"]), ["feb-a"])

    def test_bucket_counts_only_count_buckets_with_artifacts(self):
        items = [
            art("a", datetime(2024, 3, 1, 8, tzinfo=UTC)),
            art("b", datetime(2024, 3, 20, 8, tzinfo=UTC)),
        ]
        plan = plan_retention(items, daily=5, keep_latest=0)
        self.assertEqual(names(plan["keep"]), ["b", "a"])

    def test_reasons_record_each_granularity(self):
        items = [
            art("new", datetime(2024, 3, 15, 12, tzinfo=UTC)),
            art("old", datetime(2024, 3, 15, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(items, hourly=1, daily=1, weekly=1, monthly=1, keep_latest=1)
        new = plan["keep"][0]
        self.assertEqual(new["reasons"], ["latest", "hourly", "daily", "weekly", "monthly"])
        self.assertEqual(plan["prune"][0]["name"], "old")

    def test_timezone_aware_non_utc_is_converted_before_bucketing(self):
        plus_two = timezone(timedelta(hours=2))
        # 2024-03-11 01:30 at +02:00 is 2024-03-10 23:30 UTC, the newest of
        # the UTC day 2024-03-10, so it wins that day over the 12:00 UTC entry.
        items = [
            art("local", datetime(2024, 3, 11, 1, 30, tzinfo=plus_two)),
            art("utc-day", datetime(2024, 3, 10, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, daily=1, keep_latest=0)
        self.assertEqual(names(plan["keep"]), ["local"])
        self.assertEqual(plan["keep"][0]["timestamp"].utcoffset(), timedelta(0))
        self.assertEqual(plan["keep"][0]["timestamp"].hour, 23)
        self.assertEqual(names(plan["prune"]), ["utc-day"])

    def test_input_order_does_not_matter(self):
        items = [art(f"n{i}", BASE - timedelta(days=i)) for i in range(6)]
        forward = plan_retention(items, daily=2, keep_latest=1)
        backward = plan_retention(list(reversed(items)), daily=2, keep_latest=1)
        self.assertEqual(forward, backward)


class TestPinned(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self):
        items = [
            art("old-pinned", BASE - timedelta(days=100), size=50, pinned=True),
            art("new", BASE, size=1),
            art("old", BASE - timedelta(days=1), size=2),
        ]
        plan = plan_retention(items)
        self.assertEqual(names(plan["keep"]), ["new", "old-pinned"])
        self.assertEqual(plan["keep"][1]["reasons"], ["pinned"])
        self.assertEqual(names(plan["prune"]), ["old"])

    def test_pinned_does_not_consume_bucket_slots(self):
        items = [
            art("pin", datetime(2024, 3, 15, 9, tzinfo=UTC), pinned=True),
            art("today", datetime(2024, 3, 15, 8, tzinfo=UTC)),
            art("yesterday", datetime(2024, 3, 14, 8, tzinfo=UTC)),
        ]
        plan = plan_retention(items, daily=2, keep_latest=0)
        self.assertEqual(names(plan["keep"]), ["pin", "today", "yesterday"])
        self.assertEqual(plan["prune"], [])

    def test_pinned_false_is_default(self):
        plan = plan_retention([art("a", BASE, pinned=False), art("b", BASE - timedelta(days=1))])
        self.assertEqual(names(plan["keep"]), ["a"])
        self.assertEqual(names(plan["prune"]), ["b"])

    def test_pinned_artifact_never_pruned_under_any_policy(self):
        items = [art(f"p{i}", BASE - timedelta(hours=i), pinned=True) for i in range(4)]
        plan = plan_retention(items, keep_latest=0)
        self.assertEqual(plan["prune"], [])
        self.assertEqual(len(plan["keep"]), 4)


class TestBytesAndValidation(unittest.TestCase):
    def test_reclaimed_bytes_sum_only_pruned(self):
        items = [
            art("a", BASE, size=100),
            art("b", BASE - timedelta(days=1), size=200),
            art("c", BASE - timedelta(days=2), size=400, pinned=True),
            art("d", BASE - timedelta(days=3), size=800),
        ]
        plan = plan_retention(items, keep_latest=1)
        self.assertEqual(plan["kept_bytes"], 500)
        self.assertEqual(plan["reclaimed_bytes"], 1000)
        self.assertEqual(names(plan["prune"]), ["b", "d"])

    def test_protected_artifacts_never_marked_for_deletion(self):
        items = [
            art("latest", BASE, size=1),
            art("pinned-old", BASE - timedelta(days=400), size=2, pinned=True),
            art("day-1", BASE - timedelta(days=1), size=4),
            art("day-2", BASE - timedelta(days=2), size=8),
            art("day-3", BASE - timedelta(days=3), size=16),
        ]
        plan = plan_retention(items, daily=1, keep_latest=2)
        kept = set(names(plan["keep"]))
        pruned = set(names(plan["prune"]))
        self.assertEqual(kept & pruned, set())
        self.assertEqual(kept | pruned, {item["name"] for item in items})
        self.assertIn("pinned-old", kept)
        self.assertIn("latest", kept)
        self.assertIn("day-1", kept)
        self.assertEqual(names(plan["prune"]), ["day-2", "day-3"])
        self.assertEqual(plan["reclaimed_bytes"], 24)
        self.assertEqual(plan["kept_bytes"], 1 + 2 + 4)

    def test_zero_size_artifacts_allowed(self):
        plan = plan_retention([art("z", BASE, size=0), art("y", BASE - timedelta(days=1), size=0)])
        self.assertEqual(plan["reclaimed_bytes"], 0)
        self.assertEqual(plan["kept_bytes"], 0)

    def test_rejects_naive_timestamp(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))])

    def test_rejects_empty_or_non_string_name(self):
        with self.assertRaises(ValueError):
            plan_retention([art("  ", BASE)])
        with self.assertRaises(ValueError):
            plan_retention([{"name": None, "timestamp": BASE, "size_bytes": 1}])

    def test_rejects_duplicate_names(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE - timedelta(days=1))])

    def test_rejects_negative_size(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, size=-1)])

    def test_rejects_non_int_size(self):
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, size=1.5)])

    def test_rejects_non_bool_pinned(self):
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, pinned="yes")])

    def test_rejects_non_datetime_timestamp(self):
        with self.assertRaises(TypeError):
            plan_retention([{"name": "a", "timestamp": "2024-01-01", "size_bytes": 1}])

    def test_rejects_negative_counts(self):
        with self.assertRaises(ValueError):
            plan_retention([], daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([], keep_latest=-1)

    def test_rejects_bool_and_non_int_counts(self):
        with self.assertRaises(TypeError):
            plan_retention([], hourly=True)
        with self.assertRaises(TypeError):
            plan_retention([], monthly=1.0)

    def test_rejects_non_sequence_artifacts(self):
        with self.assertRaises(TypeError):
            plan_retention("abc")
        with self.assertRaises(TypeError):
            plan_retention({"name": "a"})
        with self.assertRaises(TypeError):
            plan_retention([42])


if __name__ == "__main__":
    unittest.main()
