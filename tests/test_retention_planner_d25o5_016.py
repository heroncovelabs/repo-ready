import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_016 import plan_retention

UTC = timezone.utc


def art(name, when, size=1, pinned=None):
    item = {"name": name, "created_at": when, "size_bytes": size}
    if pinned is not None:
        item["pinned"] = pinned
    return item


# Newest first: a, b, c, d, e, f
A = art("a", datetime(2024, 3, 10, 12, 30, tzinfo=UTC), 100)
B = art("b", datetime(2024, 3, 10, 12, 10, tzinfo=UTC), 200)
C = art("c", datetime(2024, 3, 10, 9, 0, tzinfo=UTC), 300)
D = art("d", datetime(2024, 3, 9, 23, 0, tzinfo=UTC), 400)
E = art("e", datetime(2024, 2, 15, 10, 0, tzinfo=UTC), 500)
F = art("f", datetime(2024, 1, 5, 8, 0, tzinfo=UTC), 600, pinned=True)
SAMPLE = [B, D, F, A, E, C]


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self):
        result = plan_retention(SAMPLE, hourly=2)
        self.assertEqual(result["keep"], ["a", "c", "f"])
        self.assertEqual(result["prune"], ["b", "d", "e"])
        self.assertEqual(result["reasons"]["a"], ["hourly", "latest"])
        self.assertEqual(result["reasons"]["c"], ["hourly"])

    def test_daily_keeps_newest_per_day(self):
        result = plan_retention(SAMPLE, daily=2)
        self.assertEqual(result["keep"], ["a", "d", "f"])
        self.assertEqual(result["prune"], ["b", "c", "e"])

    def test_weekly_treats_iso_week_as_one_bucket(self):
        # 2024-03-09 and 2024-03-10 share ISO week 10.
        result = plan_retention(SAMPLE, weekly=1, latest=0)
        self.assertEqual(result["keep"], ["a", "f"])
        self.assertEqual(result["prune"], ["b", "c", "d", "e"])

    def test_weekly_two_buckets_reaches_previous_week(self):
        result = plan_retention(SAMPLE, weekly=2, latest=0)
        self.assertEqual(result["keep"], ["a", "e", "f"])

    def test_monthly_keeps_newest_per_month(self):
        result = plan_retention(SAMPLE, monthly=2, latest=0)
        self.assertEqual(result["keep"], ["a", "e", "f"])
        self.assertEqual(result["reasons"]["e"], ["monthly"])

    def test_bucket_boundary_at_midnight_utc(self):
        arts = [
            art("late", datetime(2024, 5, 1, 0, 0, tzinfo=UTC)),
            art("early", datetime(2024, 4, 30, 23, 59, 59, tzinfo=UTC)),
        ]
        result = plan_retention(arts, daily=2, latest=0)
        self.assertEqual(result["keep"], ["late", "early"])
        result = plan_retention(arts, monthly=1, latest=0)
        self.assertEqual(result["keep"], ["late"])

    def test_week_boundary_sunday_to_monday(self):
        arts = [
            art("mon", datetime(2024, 3, 11, 0, 0, tzinfo=UTC)),
            art("sun", datetime(2024, 3, 10, 23, 59, tzinfo=UTC)),
        ]
        result = plan_retention(arts, weekly=2, latest=0)
        self.assertEqual(result["keep"], ["mon", "sun"])
        result = plan_retention(arts, weekly=1, latest=0)
        self.assertEqual(result["keep"], ["mon"])


class TestTimezones(unittest.TestCase):
    def test_offset_timestamps_are_converted_to_utc(self):
        plus_two = timezone(timedelta(hours=2))
        # 14:00+02:00 is 12:00 UTC, the same hour as "a" and newer than "b" in UTC.
        arts = [
            art("local", datetime(2024, 3, 10, 14, 5, tzinfo=plus_two)),
            art("utc", datetime(2024, 3, 10, 11, 50, tzinfo=UTC)),
        ]
        result = plan_retention(arts, hourly=1, latest=0)
        self.assertEqual(result["keep"], ["local"])
        self.assertEqual(result["prune"], ["utc"])

    def test_naive_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            plan_retention([art("x", datetime(2024, 3, 10, 12, 0))])

    def test_non_datetime_timestamp_is_rejected(self):
        with self.assertRaises(TypeError):
            plan_retention([art("x", "2024-03-10T12:00:00Z")])


class TestPinsAndFloor(unittest.TestCase):
    def test_zero_counts_keep_only_latest_floor(self):
        result = plan_retention(SAMPLE)
        self.assertEqual(result["keep"], ["a", "f"])
        self.assertEqual(result["reasons"]["a"], ["latest"])

    def test_latest_floor_protects_n_newest(self):
        result = plan_retention(SAMPLE, latest=3)
        self.assertEqual(result["keep"], ["a", "b", "c", "f"])
        self.assertEqual(result["reasons"]["b"], ["latest"])

    def test_latest_zero_allows_full_prune(self):
        result = plan_retention([A, B], latest=0)
        self.assertEqual(result["keep"], [])
        self.assertEqual(result["prune"], ["a", "b"])
        self.assertEqual(result["reclaimed_bytes"], 300)

    def test_pinned_artifact_survives_zero_counts(self):
        result = plan_retention([A, B, art("p", datetime(2020, 1, 1, tzinfo=UTC), pinned=True)], latest=0)
        self.assertEqual(result["keep"], ["p"])
        self.assertEqual(result["reasons"]["p"], ["pinned"])
        self.assertEqual(result["prune"], ["a", "b"])

    def test_pinned_defaults_to_false(self):
        result = plan_retention([A, B], latest=1)
        self.assertEqual(result["prune"], ["b"])

    def test_pinned_is_never_pruned_even_when_bucket_loses(self):
        pinned_old = art("old", datetime(2023, 1, 1, tzinfo=UTC), 10, pinned=True)
        result = plan_retention([A, pinned_old], hourly=1, daily=1, weekly=1, monthly=1, latest=0)
        self.assertIn("old", result["keep"])
        self.assertNotIn("old", result["prune"])

    def test_no_pinned_or_floor_artifact_is_pruned(self):
        arts = [art(f"n{i}", datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=i), i + 1, pinned=(i % 4 == 0)) for i in range(20)]
        result = plan_retention(arts, hourly=1, daily=1, latest=2)
        pinned_names = {item["name"] for item in arts if item["pinned"]}
        self.assertTrue(pinned_names.isdisjoint(result["prune"]))
        self.assertTrue({"n19", "n18"}.isdisjoint(result["prune"]))


class TestBytes(unittest.TestCase):
    def test_reclaimed_and_kept_bytes(self):
        result = plan_retention(SAMPLE, hourly=2)
        self.assertEqual(result["reclaimed_bytes"], 200 + 400 + 500)
        self.assertEqual(result["kept_bytes"], 100 + 300 + 600)
        total = sum(item["size_bytes"] for item in SAMPLE)
        self.assertEqual(result["reclaimed_bytes"] + result["kept_bytes"], total)

    def test_all_pruned_reclaims_everything_kept_zero(self):
        result = plan_retention([A, B], latest=0)
        self.assertEqual(result["reclaimed_bytes"], 300)
        self.assertEqual(result["kept_bytes"], 0)


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self):
        result = plan_retention([], hourly=3, latest=2)
        self.assertEqual(
            result,
            {"keep": [], "prune": [], "reclaimed_bytes": 0, "kept_bytes": 0, "reasons": {}},
        )

    def test_rejects_non_sequence(self):
        with self.assertRaises(TypeError):
            plan_retention("abc")
        with self.assertRaises(TypeError):
            plan_retention(None)

    def test_rejects_non_mapping_artifact(self):
        with self.assertRaises(TypeError):
            plan_retention(["x"])

    def test_rejects_empty_name(self):
        with self.assertRaises(ValueError):
            plan_retention([art("  ", datetime(2024, 1, 1, tzinfo=UTC))])

    def test_rejects_duplicate_names(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1, tzinfo=UTC)), art("a", datetime(2024, 1, 2, tzinfo=UTC))])

    def test_rejects_negative_size(self):
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1, tzinfo=UTC), -1)])

    def test_rejects_bool_size(self):
        with self.assertRaises(TypeError):
            plan_retention([art("a", datetime(2024, 1, 1, tzinfo=UTC), True)])

    def test_rejects_non_bool_pinned(self):
        with self.assertRaises(TypeError):
            plan_retention([art("a", datetime(2024, 1, 1, tzinfo=UTC), pinned="yes")])

    def test_rejects_negative_or_non_int_counts(self):
        with self.assertRaises(ValueError):
            plan_retention(SAMPLE, daily=-1)
        with self.assertRaises(TypeError):
            plan_retention(SAMPLE, monthly=1.5)
        with self.assertRaises(ValueError):
            plan_retention(SAMPLE, latest=-1)


if __name__ == "__main__":
    unittest.main()
