import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_064 import plan_retention


def artifact(name: str, created: str, size: int = 100, pinned: bool = False) -> dict:
    return {"name": name, "created_at": created, "size_bytes": size, "pinned": pinned}


class TestHourlyAndDailyBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        items = [
            artifact("a", "2024-03-10T10:00:00+00:00", 10),
            artifact("b", "2024-03-10T10:30:00+00:00", 20),
            artifact("c", "2024-03-10T09:15:00+00:00", 30),
            artifact("d", "2024-03-10T08:00:00+00:00", 40),
        ]
        result = plan_retention(items, hourly=2, latest=0)
        self.assertEqual(result["keep"], ["b", "c"])
        self.assertEqual(result["prune"], ["a", "d"])
        self.assertEqual(result["reclaimed_bytes"], 50)
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["protected"], [])

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        items = [
            artifact("before", "2024-03-10T23:59:59+00:00", 5),
            artifact("after", "2024-03-11T00:00:00+00:00", 7),
        ]
        one = plan_retention(items, daily=1, latest=0)
        self.assertEqual(one["keep"], ["after"])
        self.assertEqual(one["prune"], ["before"])
        self.assertEqual(one["reclaimed_bytes"], 5)
        two = plan_retention(items, daily=2, latest=0)
        self.assertEqual(two["keep"], ["after", "before"])
        self.assertEqual(two["reclaimed_bytes"], 0)


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_before_bucketing(self) -> None:
        # 2024-03-10T23:30-05:00 is 2024-03-11T04:30 UTC, so it is the newer day.
        items = [
            artifact("local", "2024-03-10T23:30:00-05:00", 1),
            artifact("utc", "2024-03-11T01:00:00+00:00", 2),
        ]
        result = plan_retention(items, daily=1, latest=0)
        self.assertEqual(result["keep"], ["local"])
        self.assertEqual(result["prune"], ["utc"])

    def test_z_suffix_and_datetime_objects_are_accepted(self) -> None:
        items = [
            artifact("z", "2024-06-01T12:00:00Z", 3),
            {
                "name": "obj",
                "created_at": datetime(2024, 6, 1, 8, 0, tzinfo=timezone.utc),
                "size_bytes": 4,
            },
        ]
        result = plan_retention(items, hourly=5, latest=0)
        self.assertEqual(result["keep"], ["z", "obj"])
        self.assertEqual(result["reclaimed_bytes"], 0)

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([artifact("n", "2024-03-10T10:00:00")])

    def test_unparsable_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([artifact("n", "yesterday")])

    def test_non_datetime_timestamp_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([{"name": "n", "created_at": 1700000000, "size_bytes": 1}])


class TestWeeklyAndMonthlyBuckets(unittest.TestCase):
    def test_weekly_uses_iso_weeks(self) -> None:
        # 2024-03-10 is a Sunday (ISO week 10); 2024-03-11 is Monday (week 11).
        items = [
            artifact("sun", "2024-03-10T12:00:00+00:00", 8),
            artifact("mon", "2024-03-11T12:00:00+00:00", 9),
        ]
        one = plan_retention(items, weekly=1, latest=0)
        self.assertEqual(one["keep"], ["mon"])
        self.assertEqual(one["reclaimed_bytes"], 8)
        two = plan_retention(items, weekly=2, latest=0)
        self.assertEqual(two["keep"], ["mon", "sun"])

    def test_monthly_boundary(self) -> None:
        items = [
            artifact("feb", "2024-02-29T23:00:00+00:00", 11),
            artifact("mar", "2024-03-01T01:00:00+00:00", 13),
        ]
        result = plan_retention(items, monthly=1, latest=0)
        self.assertEqual(result["keep"], ["mar"])
        self.assertEqual(result["prune"], ["feb"])
        self.assertEqual(result["reclaimed_bytes"], 11)

    def test_combined_gfs_counts(self) -> None:
        items = [
            artifact("h1", "2024-03-10T10:00:00+00:00", 1),
            artifact("h0", "2024-03-10T10:30:00+00:00", 2),
            artifact("d0", "2024-03-09T10:00:00+00:00", 4),
            artifact("m0", "2024-01-15T10:00:00+00:00", 8),
        ]
        result = plan_retention(items, hourly=1, daily=2, monthly=2, latest=0)
        self.assertEqual(result["keep"], ["h0", "d0", "m0"])
        self.assertEqual(result["prune"], ["h1"])
        self.assertEqual(result["reclaimed_bytes"], 1)


class TestPinsAndFloor(unittest.TestCase):
    def test_pinned_artifact_kept_with_zero_counts(self) -> None:
        items = [
            artifact("old-pin", "2023-01-01T00:00:00+00:00", 50, pinned=True),
            artifact("new", "2024-03-10T00:00:00+00:00", 20),
            artifact("mid", "2024-02-10T00:00:00+00:00", 30),
        ]
        result = plan_retention(items, latest=0)
        self.assertEqual(result["keep"], ["old-pin"])
        self.assertEqual(result["prune"], ["new", "mid"])
        self.assertEqual(result["protected"], ["old-pin"])
        self.assertEqual(result["reclaimed_bytes"], 50)

    def test_latest_floor_kept_with_zero_counts(self) -> None:
        items = [
            artifact("a", "2024-03-03T00:00:00+00:00", 1),
            artifact("b", "2024-03-02T00:00:00+00:00", 2),
            artifact("c", "2024-03-01T00:00:00+00:00", 4),
        ]
        result = plan_retention(items, latest=2)
        self.assertEqual(result["keep"], ["a", "b"])
        self.assertEqual(result["prune"], ["c"])
        self.assertEqual(result["protected"], ["a", "b"])
        self.assertEqual(result["reclaimed_bytes"], 4)

    def test_default_floor_keeps_newest_even_with_zero_counts(self) -> None:
        items = [
            artifact("a", "2024-03-03T00:00:00+00:00", 1),
            artifact("b", "2024-03-02T00:00:00+00:00", 2),
        ]
        result = plan_retention(items)
        self.assertEqual(result["keep"], ["a"])
        self.assertEqual(result["prune"], ["b"])
        self.assertEqual(result["protected"], ["a"])
        self.assertEqual(result["reclaimed_bytes"], 2)

    def test_pinned_artifact_is_never_pruned_by_counts(self) -> None:
        base = datetime(2024, 3, 10, tzinfo=timezone.utc)
        items = [
            artifact(f"v{i}", (base - timedelta(days=i)).isoformat(), 1, pinned=(i == 5))
            for i in range(8)
        ]
        result = plan_retention(items, daily=2, latest=1)
        self.assertIn("v5", result["keep"])
        self.assertNotIn("v5", result["prune"])
        self.assertEqual(sorted(result["keep"] + result["prune"]), sorted(a["name"] for a in items))

    def test_protected_artifacts_never_pruned_and_bytes_match(self) -> None:
        items = [
            artifact("new", "2024-03-10T00:00:00+00:00", 10),
            artifact("floor", "2024-03-09T00:00:00+00:00", 20),
            artifact("pin", "2023-06-01T00:00:00+00:00", 40, pinned=True),
            artifact("gone", "2023-01-01T00:00:00+00:00", 80),
        ]
        result = plan_retention(items, latest=2)
        self.assertEqual(result["protected"], ["new", "floor", "pin"])
        self.assertEqual(result["prune"], ["gone"])
        self.assertEqual(set(result["protected"]) & set(result["prune"]), set())
        self.assertEqual(result["reclaimed_bytes"], 80)

    def test_pinned_flag_must_be_boolean(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([artifact("p", "2024-03-10T00:00:00+00:00", pinned="yes")])


class TestReclamationAndEdges(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], hourly=3),
            {"keep": [], "prune": [], "protected": [], "reclaimed_bytes": 0, "total": 0},
        )

    def test_reclaimed_bytes_sum_only_pruned(self) -> None:
        items = [
            artifact("x", "2024-03-10T00:00:00+00:00", 1000),
            artifact("y", "2024-03-09T00:00:00+00:00", 250),
            artifact("z", "2024-03-08T00:00:00+00:00", 0),
        ]
        result = plan_retention(items, daily=1, latest=0)
        self.assertEqual(result["keep"], ["x"])
        self.assertEqual(result["reclaimed_bytes"], 250)

    def test_keep_and_prune_partition_all_names(self) -> None:
        items = [artifact(f"n{i}", f"2024-03-{10 - i:02d}T00:00:00+00:00", i) for i in range(6)]
        result = plan_retention(items, daily=2, weekly=1, latest=1)
        self.assertEqual(sorted(result["keep"] + result["prune"]), sorted(a["name"] for a in items))
        self.assertEqual(set(result["keep"]) & set(result["prune"]), set())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([artifact("s", "2024-03-10T00:00:00+00:00", -1)])

    def test_non_integer_size_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([artifact("s", "2024-03-10T00:00:00+00:00", 1.5)])
        with self.assertRaises(TypeError):
            plan_retention([artifact("s", "2024-03-10T00:00:00+00:00", True)])

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(
                [
                    artifact("dup", "2024-03-10T00:00:00+00:00"),
                    artifact("dup", "2024-03-09T00:00:00+00:00"),
                ]
            )

    def test_blank_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([artifact("   ", "2024-03-10T00:00:00+00:00")])

    def test_negative_or_bool_counts_rejected(self) -> None:
        items = [artifact("a", "2024-03-10T00:00:00+00:00")]
        for kwargs in ({"hourly": -1}, {"daily": -1}, {"weekly": -1}, {"monthly": -1}, {"latest": -1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    plan_retention(items, **kwargs)
        with self.assertRaises(TypeError):
            plan_retention(items, daily=True)

    def test_rejects_non_sequence_and_non_mapping_entries(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("artifacts")
        with self.assertRaises(TypeError):
            plan_retention({"name": "a"})
        with self.assertRaises(TypeError):
            plan_retention(["not-a-mapping"])


if __name__ == "__main__":
    unittest.main()
