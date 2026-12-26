import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_079 import plan_retention

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


class TestPlanRetention(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("a", BASE),
            art("b", BASE - timedelta(minutes=10)),
            art("c", BASE - timedelta(hours=1)),
        ]
        # b (11:50) and c (11:00) share the 11:00 hour bucket; b is the newest.
        result = plan_retention(arts, hourly=2, latest=0)
        self.assertEqual(result["keep"], ["a", "b"])
        self.assertEqual(result["prune"], ["c"])
        self.assertEqual(result["reclaimed_bytes"], 10)

    def test_daily_buckets_use_utc_midnight_boundary(self) -> None:
        arts = [
            art("late", datetime(2024, 3, 15, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2024, 3, 15, 0, 0, 0, tzinfo=UTC)),
            art("prev", datetime(2024, 3, 14, 23, 0, 0, tzinfo=UTC)),
        ]
        result = plan_retention(arts, daily=2, latest=0)
        self.assertEqual(result["keep"], ["late", "prev"])
        self.assertEqual(result["prune"], ["early"])

    def test_timezone_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:00 at +02:00 is 23:00 UTC on the previous day.
        arts = [
            art("same_day_utc", datetime(2024, 3, 15, 10, 0, tzinfo=UTC)),
            art("prev_day_utc", datetime(2024, 3, 15, 1, 0, tzinfo=plus_two)),
        ]
        result = plan_retention(arts, daily=2, latest=0)
        self.assertEqual(result["keep"], ["same_day_utc", "prev_day_utc"])
        result = plan_retention(arts, daily=1, latest=0)
        self.assertEqual(result["keep"], ["same_day_utc"])
        self.assertEqual(result["prune"], ["prev_day_utc"])

    def test_weekly_buckets_follow_iso_weeks(self) -> None:
        # 2024-03-10 is a Sunday (end of ISO week 10); 2024-03-11 starts week 11.
        arts = [
            art("sun", datetime(2024, 3, 10, 20, 0, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 11, 1, 0, tzinfo=UTC)),
        ]
        result = plan_retention(arts, weekly=2, latest=0)
        self.assertEqual(result["keep"], ["mon", "sun"])
        result = plan_retention(arts, weekly=1, latest=0)
        self.assertEqual(result["keep"], ["mon"])
        self.assertEqual(result["prune"], ["sun"])

    def test_monthly_buckets_use_calendar_months(self) -> None:
        arts = [
            art("feb_end", datetime(2024, 2, 29, 23, 0, tzinfo=UTC)),
            art("mar_start", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb_start", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
        ]
        result = plan_retention(arts, monthly=2, latest=0)
        self.assertEqual(result["keep"], ["mar_start", "feb_end"])
        self.assertEqual(result["prune"], ["feb_start"])
        self.assertEqual(result["reclaimed_bytes"], 10)

    def test_counts_combine_as_union(self) -> None:
        arts = [art(f"d{i}", BASE - timedelta(days=i)) for i in range(5)]
        result = plan_retention(arts, daily=2, weekly=0, latest=0)
        self.assertEqual(result["keep"], ["d0", "d1"])
        self.assertEqual(result["prune"], ["d2", "d3", "d4"])

    def test_latest_floor_kept_even_with_zero_counts(self) -> None:
        arts = [art(f"x{i}", BASE - timedelta(days=i), size=5) for i in range(4)]
        result = plan_retention(arts)
        self.assertEqual(result["keep"], ["x0"])
        self.assertEqual(result["prune"], ["x1", "x2", "x3"])
        self.assertEqual(result["reclaimed_bytes"], 15)

    def test_latest_n_floor_keeps_n_newest(self) -> None:
        arts = [art(f"x{i}", BASE - timedelta(days=i)) for i in range(4)]
        result = plan_retention(arts, latest=2)
        self.assertEqual(result["keep"], ["x0", "x1"])
        self.assertEqual(result["prune"], ["x2", "x3"])

    def test_pinned_artifacts_are_never_pruned(self) -> None:
        arts = [
            art("new", BASE, size=1),
            art("old_pin", BASE - timedelta(days=400), size=100, pinned=True),
            art("old", BASE - timedelta(days=401), size=7),
        ]
        result = plan_retention(arts, daily=1, latest=1)
        self.assertEqual(result["keep"], ["new", "old_pin"])
        self.assertEqual(result["prune"], ["old"])
        self.assertEqual(result["reclaimed_bytes"], 7)

    def test_pinned_with_zero_counts_and_zero_latest(self) -> None:
        arts = [art("p", BASE, pinned=True), art("q", BASE - timedelta(days=1), size=4)]
        result = plan_retention(arts, latest=0)
        self.assertEqual(result["keep"], ["p"])
        self.assertEqual(result["prune"], ["q"])
        self.assertEqual(result["reclaimed_bytes"], 4)

    def test_byte_reclamation_sums_only_pruned(self) -> None:
        arts = [
            art("a", BASE, size=1000),
            art("b", BASE - timedelta(days=1), size=250),
            art("c", BASE - timedelta(days=2), size=0),
        ]
        result = plan_retention(arts, latest=1)
        self.assertEqual(result["reclaimed_bytes"], 250)

    def test_nothing_to_prune(self) -> None:
        result = plan_retention([art("a", BASE, size=3)], latest=1)
        self.assertEqual(result, {"keep": ["a"], "prune": [], "reclaimed_bytes": 0})

    def test_empty_input(self) -> None:
        result = plan_retention([], hourly=3, daily=3, latest=1)
        self.assertEqual(result, {"keep": [], "prune": [], "reclaimed_bytes": 0})

    def test_ties_on_timestamp_are_ordered_by_name(self) -> None:
        arts = [art("b", BASE), art("a", BASE)]
        result = plan_retention(arts, daily=1, latest=0)
        self.assertEqual(result["keep"], ["a"])
        self.assertEqual(result["prune"], ["b"])

    def test_no_pinned_or_latest_artifact_is_ever_pruned(self) -> None:
        arts = [art(f"v{i}", BASE - timedelta(hours=i * 7), size=i + 1, pinned=(i % 4 == 3)) for i in range(20)]
        result = plan_retention(arts, hourly=0, daily=0, weekly=0, monthly=0, latest=3)
        pinned = {a["name"] for a in arts if a["pinned"]}
        protected = {"v0", "v1", "v2"}
        self.assertTrue(pinned.isdisjoint(result["prune"]))
        self.assertTrue(protected.isdisjoint(result["prune"]))
        self.assertEqual(set(result["keep"]) | set(result["prune"]), {a["name"] for a in arts})
        self.assertEqual(
            result["reclaimed_bytes"],
            sum(a["size_bytes"] for a in arts if a["name"] in result["prune"]),
        )

    def test_accepts_iterator_input(self) -> None:
        result = plan_retention(iter([art("a", BASE)]), latest=1)
        self.assertEqual(result["keep"], ["a"])


class TestPlanRetentionErrors(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))])

    def test_non_datetime_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([{"name": "a", "created_at": "2024-01-01", "size_bytes": 1}])

    def test_missing_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([{"name": " ", "created_at": BASE, "size_bytes": 1}])

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, size=-1)])

    def test_non_integer_size_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, size=1.5)])

    def test_non_bool_pinned_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, pinned="yes")])

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE - timedelta(days=1))])

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([], daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([], latest=-1)

    def test_non_integer_count_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([], weekly=1.0)
        with self.assertRaises(TypeError):
            plan_retention([], monthly=True)

    def test_non_mapping_artifact_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["a"])

    def test_non_iterable_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(None)
        with self.assertRaises(TypeError):
            plan_retention({"name": "a"})


if __name__ == "__main__":
    unittest.main()
