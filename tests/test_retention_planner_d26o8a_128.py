import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_128 import plan_retention

UTC = timezone.utc


def art(name, when, size=1, pinned=None):
    item = {"name": name, "created_at": when, "size_bytes": size}
    if pinned is not None:
        item["pinned"] = pinned
    return item


def utc(*parts):
    return datetime(*parts, tzinfo=UTC)


class TestBucketing(unittest.TestCase):
    def setUp(self):
        self.artifacts = [
            art("a1", utc(2024, 3, 10, 10, 50), 10),
            art("a2", utc(2024, 3, 10, 10, 5), 20),
            art("a3", utc(2024, 3, 10, 9, 30), 30),
            art("a4", utc(2024, 3, 10, 8, 0), 40),
        ]

    def test_hourly_keeps_newest_per_hour(self):
        plan = plan_retention(self.artifacts, hourly=2)
        self.assertEqual(plan["keep"], ["a1", "a3"])
        self.assertEqual(plan["prune"], ["a2", "a4"])
        self.assertEqual(plan["reasons"], {"a1": ["hourly"], "a3": ["hourly"]})

    def test_hourly_bucket_boundary_at_top_of_hour(self):
        arts = [art("late", utc(2024, 3, 10, 10, 59, 59)), art("next", utc(2024, 3, 10, 11, 0))]
        plan = plan_retention(arts, hourly=2)
        self.assertEqual(plan["keep"], ["next", "late"])

    def test_daily_boundary_at_utc_midnight(self):
        arts = [art("before", utc(2024, 3, 10, 23, 59)), art("after", utc(2024, 3, 11, 0, 0))]
        self.assertEqual(plan_retention(arts, daily=1)["keep"], ["after"])
        self.assertEqual(plan_retention(arts, daily=2)["keep"], ["after", "before"])

    def test_weekly_uses_iso_weeks(self):
        # 2024-03-10 is a Sunday (ISO week 10); 2024-03-11 starts ISO week 11.
        arts = [art("sun", utc(2024, 3, 10, 12)), art("mon", utc(2024, 3, 11, 12))]
        self.assertEqual(plan_retention(arts, weekly=1)["keep"], ["mon"])
        self.assertEqual(plan_retention(arts, weekly=2)["keep"], ["mon", "sun"])

    def test_monthly_boundary(self):
        arts = [art("feb", utc(2024, 2, 29, 23, 0)), art("mar", utc(2024, 3, 1, 0, 0))]
        self.assertEqual(plan_retention(arts, monthly=1)["keep"], ["mar"])

    def test_timezone_aware_timestamps_bucket_in_utc(self):
        plus_two = timezone(timedelta(hours=2))
        # 2024-03-10 01:30 at UTC+2 is 2024-03-09 23:30 UTC.
        arts = [
            art("local", datetime(2024, 3, 10, 1, 30, tzinfo=plus_two)),
            art("utc-same-day", utc(2024, 3, 9, 12, 0)),
        ]
        plan = plan_retention(arts, daily=1)
        self.assertEqual(plan["keep"], ["local"])
        self.assertEqual(plan["prune"], ["utc-same-day"])

    def test_naive_datetime_is_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2024, 3, 10, 1, 0))], daily=1)

    def test_unsorted_input_is_handled(self):
        plan = plan_retention(list(reversed(self.artifacts)), hourly=2)
        self.assertEqual(plan["keep"], ["a1", "a3"])


class TestProtection(unittest.TestCase):
    def test_zero_counts_prune_everything_unpinned(self):
        arts = [art("x", utc(2024, 1, 1), 5), art("y", utc(2024, 1, 2), 7)]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["y", "x"])
        self.assertEqual(plan["reclaimed_bytes"], 12)
        self.assertEqual(plan["kept_bytes"], 0)

    def test_latest_floor_keeps_newest_even_with_zero_counts(self):
        arts = [
            art("old", utc(2024, 1, 1), 1),
            art("mid", utc(2024, 1, 2), 2),
            art("new", utc(2024, 1, 3), 4),
        ]
        plan = plan_retention(arts, latest=2)
        self.assertEqual(plan["keep"], ["new", "mid"])
        self.assertEqual(plan["prune"], ["old"])
        self.assertEqual(plan["reasons"]["new"], ["latest"])

    def test_pinned_artifact_survives_zero_counts(self):
        arts = [art("pin", utc(2020, 1, 1), 100, pinned=True), art("other", utc(2024, 1, 1), 1)]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], ["pin"])
        self.assertEqual(plan["prune"], ["other"])
        self.assertEqual(plan["reasons"], {"pin": ["pinned"]})
        self.assertEqual(plan["reclaimed_bytes"], 1)
        self.assertEqual(plan["kept_bytes"], 100)

    def test_pinned_default_is_false(self):
        plan = plan_retention([art("x", utc(2024, 1, 1))])
        self.assertEqual(plan["prune"], ["x"])

    def test_reasons_list_every_reason(self):
        arts = [art("n", utc(2024, 5, 5, 12), pinned=True)]
        plan = plan_retention(arts, hourly=1, daily=1, weekly=1, monthly=1, latest=1)
        self.assertEqual(plan["reasons"], {"n": ["daily", "hourly", "latest", "monthly", "pinned", "weekly"]})

    def test_pinned_never_appears_in_prune(self):
        arts = [art("p%d" % i, utc(2024, 1, i + 1), pinned=(i % 2 == 0)) for i in range(6)]
        plan = plan_retention(arts, hourly=0, daily=1)
        pinned = {a["name"] for a in arts if a["pinned"]}
        self.assertTrue(pinned.isdisjoint(plan["prune"]))
        self.assertTrue(pinned.issubset(plan["keep"]))


class TestBytesAndEdges(unittest.TestCase):
    def test_reclaimed_and_kept_bytes_sum_to_total(self):
        arts = [
            art("a", utc(2024, 3, 10, 10), 100),
            art("b", utc(2024, 3, 10, 9), 250),
            art("c", utc(2024, 3, 9, 9), 1000, pinned=True),
        ]
        plan = plan_retention(arts, daily=1)
        self.assertEqual(plan["keep"], ["a", "c"])
        self.assertEqual(plan["prune"], ["b"])
        self.assertEqual(plan["reclaimed_bytes"], 250)
        self.assertEqual(plan["kept_bytes"], 1100)

    def test_empty_input(self):
        plan = plan_retention([], hourly=3, latest=2)
        self.assertEqual(plan, {"keep": [], "prune": [], "reclaimed_bytes": 0, "kept_bytes": 0, "reasons": {}})

    def test_name_is_stripped(self):
        plan = plan_retention([art("  build  ", utc(2024, 1, 1))], latest=1)
        self.assertEqual(plan["keep"], ["build"])

    def test_negative_count_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([], daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([], latest=-1)

    def test_bool_count_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([], monthly=True)

    def test_duplicate_name_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("x", utc(2024, 1, 1)), art("x", utc(2024, 1, 2))])

    def test_bad_name_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("  ", utc(2024, 1, 1))])

    def test_bad_size_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("x", utc(2024, 1, 1), size=-1)])
        with self.assertRaises(ValueError):
            plan_retention([art("x", utc(2024, 1, 1), size=True)])

    def test_bad_pinned_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("x", utc(2024, 1, 1), pinned="yes")])

    def test_malformed_containers_rejected(self):
        with self.assertRaises(TypeError):
            plan_retention("abc")
        with self.assertRaises(TypeError):
            plan_retention({"name": "x"})
        with self.assertRaises(TypeError):
            plan_retention(["not a mapping"])


if __name__ == "__main__":
    unittest.main()
