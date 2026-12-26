import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_152 import plan_retention

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


class TestRetentionPlanner(unittest.TestCase):
    def test_zero_counts_keep_only_latest_floor(self) -> None:
        arts = [art("a", BASE), art("b", BASE - timedelta(hours=1), size=5)]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["prune"], ["b"])
        self.assertEqual(plan["reclaimed_bytes"], 5)
        self.assertEqual(plan["reasons"]["a"], ["latest"])
        self.assertEqual(plan["reasons"]["b"], [])
        self.assertEqual(plan["total"], 2)

    def test_min_latest_floor_survives_zero_counts(self) -> None:
        arts = [art(f"n{i}", BASE - timedelta(days=i), size=1) for i in range(4)]
        plan = plan_retention(arts, min_latest=3)
        self.assertEqual(plan["keep"], ["n0", "n1", "n2"])
        self.assertEqual(plan["prune"], ["n3"])
        self.assertEqual(plan["reclaimed_bytes"], 1)

    def test_min_latest_zero_with_no_counts_prunes_everything(self) -> None:
        arts = [art("a", BASE, size=7)]
        plan = plan_retention(arts, min_latest=0)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["a"])
        self.assertEqual(plan["reclaimed_bytes"], 7)

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([]),
            {"keep": [], "prune": [], "reclaimed_bytes": 0, "reasons": {}, "total": 0},
        )

    def test_hourly_buckets_keep_newest_per_hour(self) -> None:
        arts = [
            art("h12-late", BASE.replace(minute=50)),
            art("h12-early", BASE.replace(minute=5)),
            art("h11", BASE.replace(hour=11)),
            art("h10", BASE.replace(hour=10)),
        ]
        plan = plan_retention(arts, hourly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["h12-late", "h11"])
        self.assertEqual(plan["prune"], ["h12-early", "h10"])
        self.assertEqual(plan["reasons"]["h12-late"], ["hourly"])

    def test_daily_buckets_use_utc_dates(self) -> None:
        arts = [
            art("d15", datetime(2024, 3, 15, 0, 30, tzinfo=UTC)),
            art("d14", datetime(2024, 3, 14, 23, 59, tzinfo=UTC)),
            art("d13", datetime(2024, 3, 13, 10, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=2, min_latest=0)
        self.assertEqual(plan["keep"], ["d15", "d14"])
        self.assertEqual(plan["prune"], ["d13"])

    def test_timezone_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2024-03-15 01:30+02:00 is 2024-03-14 23:30 UTC, the previous UTC day.
        arts = [
            art("day15", datetime(2024, 3, 15, 0, 10, tzinfo=UTC)),
            art("day14", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two)),
        ]
        plan = plan_retention(arts, daily=2, min_latest=0)
        self.assertEqual(plan["keep"], ["day15", "day14"])
        plan = plan_retention(arts, daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["day15"])

    def test_iso_string_timestamp_with_z_suffix(self) -> None:
        arts = [
            {"name": "z1", "created_at": "2024-03-15T12:00:00Z", "size_bytes": 3},
            {"name": "z2", "created_at": "2024-03-14T12:00:00+00:00", "size_bytes": 4},
        ]
        plan = plan_retention(arts, daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["z1"])
        self.assertEqual(plan["prune"], ["z2"])
        self.assertEqual(plan["reclaimed_bytes"], 4)

    def test_weekly_buckets_use_iso_weeks(self) -> None:
        # 2024-03-11 (Mon) and 2024-03-17 (Sun) share ISO week 11; 2024-03-18 is week 12.
        arts = [
            art("w12", datetime(2024, 3, 18, 8, 0, tzinfo=UTC)),
            art("w11-sun", datetime(2024, 3, 17, 8, 0, tzinfo=UTC)),
            art("w11-mon", datetime(2024, 3, 11, 8, 0, tzinfo=UTC)),
            art("w10", datetime(2024, 3, 10, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, weekly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["w12", "w11-sun"])
        self.assertEqual(plan["prune"], ["w11-mon", "w10"])

    def test_monthly_buckets_and_year_boundary(self) -> None:
        arts = [
            art("jan24", datetime(2024, 1, 31, 23, 0, tzinfo=UTC)),
            art("dec23", datetime(2023, 12, 31, 23, 0, tzinfo=UTC)),
            art("dec23-early", datetime(2023, 12, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, monthly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["jan24", "dec23"])
        self.assertEqual(plan["prune"], ["dec23-early"])

    def test_granularities_combine_and_reasons_are_listed(self) -> None:
        arts = [
            art("new", BASE),
            art("older", BASE - timedelta(days=1)),
        ]
        plan = plan_retention(arts, hourly=1, daily=2, min_latest=0)
        self.assertEqual(plan["reasons"]["new"], ["hourly", "daily"])
        self.assertEqual(plan["reasons"]["older"], ["daily"])
        self.assertEqual(plan["keep"], ["new", "older"])
        self.assertEqual(plan["prune"], [])

    def test_pinned_artifact_is_always_kept(self) -> None:
        arts = [
            art("pinned-old", BASE - timedelta(days=400), size=100, pinned=True),
            art("new", BASE, size=1),
            art("old", BASE - timedelta(days=400, hours=1), size=50),
        ]
        plan = plan_retention(arts, min_latest=1)
        self.assertIn("pinned-old", plan["keep"])
        self.assertEqual(plan["reasons"]["pinned-old"], ["pinned"])
        self.assertNotIn("pinned-old", plan["prune"])
        self.assertEqual(plan["prune"], ["old"])
        self.assertEqual(plan["reclaimed_bytes"], 50)

    def test_pinned_artifacts_do_not_consume_bucket_slots(self) -> None:
        arts = [
            art("pin", BASE, pinned=True),
            art("free", BASE - timedelta(hours=1)),
        ]
        plan = plan_retention(arts, hourly=1, min_latest=0)
        self.assertEqual(plan["reasons"]["free"], ["hourly"])
        self.assertEqual(plan["keep"], ["pin", "free"])

    def test_no_pinned_or_floor_artifact_is_ever_pruned(self) -> None:
        arts = [art(f"a{i}", BASE - timedelta(hours=i), size=i + 1, pinned=i % 3 == 0) for i in range(12)]
        plan = plan_retention(arts, hourly=0, daily=0, weekly=0, monthly=0, min_latest=2)
        pruned = set(plan["prune"])
        for item in arts:
            if item["pinned"]:
                self.assertNotIn(item["name"], pruned)
        self.assertNotIn("a0", pruned)
        self.assertNotIn("a1", pruned)
        self.assertEqual(plan["reclaimed_bytes"], sum(i + 1 for i in range(12) if i % 3 != 0 and i >= 2))

    def test_reclaimed_bytes_sums_only_pruned(self) -> None:
        arts = [
            art("keep-a", BASE, size=1000),
            art("prune-b", BASE - timedelta(days=1), size=250),
            art("prune-c", BASE - timedelta(days=2), size=125),
        ]
        plan = plan_retention(arts, min_latest=1)
        self.assertEqual(plan["reclaimed_bytes"], 375)

    def test_input_order_does_not_change_plan(self) -> None:
        arts = [art(f"x{i}", BASE - timedelta(hours=i * 7)) for i in range(10)]
        self.assertEqual(
            plan_retention(arts, hourly=3, daily=2),
            plan_retention(list(reversed(arts)), hourly=3, daily=2),
        )

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 3, 15, 12, 0))])

    def test_rejects_invalid_iso_string(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([{"name": "a", "created_at": "not-a-date", "size_bytes": 1}])

    def test_rejects_malformed_artifacts(self) -> None:
        cases = [
            {"name": "", "created_at": BASE, "size_bytes": 1},
            {"name": "a", "created_at": BASE, "size_bytes": -1},
            {"name": "a", "created_at": BASE, "size_bytes": True},
            {"name": "a", "created_at": BASE, "size_bytes": 1, "pinned": "yes"},
            {"name": "a", "size_bytes": 1},
        ]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    plan_retention([case])

    def test_rejects_non_mapping_artifact(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["not a mapping"])

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE - timedelta(hours=1))])

    def test_rejects_negative_or_non_integer_counts(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([], hourly=-1)
        with self.assertRaises(ValueError):
            plan_retention([], min_latest=-2)
        with self.assertRaises(TypeError):
            plan_retention([], daily=1.5)
        with self.assertRaises(TypeError):
            plan_retention([], weekly=True)

    def test_rejects_non_iterable_artifacts(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(None)
        with self.assertRaises(TypeError):
            plan_retention({"name": "a"})


if __name__ == "__main__":
    unittest.main()
