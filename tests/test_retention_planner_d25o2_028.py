import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o2_028 import plan_retention

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


class TestPlanRetention(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("a", BASE),
            art("b", BASE + timedelta(minutes=10)),
            art("c", BASE - timedelta(hours=1)),
            art("d", BASE - timedelta(hours=1, minutes=30)),
        ]
        result = plan_retention(arts, hourly=2, latest=0)
        self.assertEqual(result["keep"], ["b", "c"])
        self.assertEqual(result["prune"], ["a", "d"])
        self.assertEqual(result["reclaimed_bytes"], 20)

    def test_daily_keeps_newest_per_utc_day(self) -> None:
        arts = [
            art("d1", datetime(2024, 3, 15, 1, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 15, 23, 59, tzinfo=UTC)),
            art("d3", datetime(2024, 3, 14, 10, tzinfo=UTC)),
        ]
        result = plan_retention(arts, daily=2, latest=0)
        self.assertEqual(result["keep"], ["d2", "d3"])
        self.assertEqual(result["prune"], ["d1"])

    def test_weekly_uses_iso_weeks_monday_start(self) -> None:
        # 2024-03-10 is a Sunday (ISO week 10), 2024-03-11 is Monday (week 11).
        arts = [
            art("sun", datetime(2024, 3, 10, 20, tzinfo=UTC)),
            art("mon", datetime(2024, 3, 11, 1, tzinfo=UTC)),
            art("mon2", datetime(2024, 3, 11, 5, tzinfo=UTC)),
        ]
        result = plan_retention(arts, weekly=2, latest=0)
        self.assertEqual(result["keep"], ["mon2", "sun"])
        self.assertEqual(result["prune"], ["mon"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        arts = [
            art("mar", datetime(2024, 3, 1, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 29, 23, tzinfo=UTC)),
            art("feb-early", datetime(2024, 2, 1, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 31, 23, 59, 59, tzinfo=UTC)),
        ]
        result = plan_retention(arts, monthly=2, latest=0)
        self.assertEqual(result["keep"], ["mar", "feb"])
        self.assertEqual(result["prune"], ["feb-early", "jan"])

    def test_year_boundary_isolated_by_iso_week_year(self) -> None:
        # 2025-01-01 and 2024-12-30 share ISO week 2025-W01; 2024-12-29 is in 2024-W52.
        arts = [
            art("new-year", datetime(2025, 1, 1, tzinfo=UTC)),
            art("dec30", datetime(2024, 12, 30, tzinfo=UTC)),
            art("dec29", datetime(2024, 12, 29, tzinfo=UTC)),
        ]
        result = plan_retention(arts, weekly=1, latest=0)
        self.assertEqual(result["keep"], ["new-year"])
        self.assertEqual(result["prune"], ["dec30", "dec29"])
        result = plan_retention(arts, weekly=2, latest=0)
        self.assertEqual(result["keep"], ["new-year", "dec29"])
        self.assertEqual(result["prune"], ["dec30"])

    def test_non_utc_timestamps_are_converted_before_bucketing(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2024-03-15 01:30 at UTC+2 is 2024-03-14 23:30 UTC, so it is in the
        # UTC day of 2024-03-14 and older than 2024-03-15 00:30 UTC.
        arts = [
            art("local", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two)),
            art("utc-next", datetime(2024, 3, 15, 0, 30, tzinfo=UTC)),
        ]
        result = plan_retention(arts, daily=1, latest=0)
        self.assertEqual(result["keep"], ["utc-next"])
        self.assertEqual(result["prune"], ["local"])
        result = plan_retention(arts, daily=2, latest=0)
        self.assertEqual(result["keep"], ["utc-next", "local"])
        self.assertEqual(result["prune"], [])

    def test_zero_counts_still_keep_latest_floor(self) -> None:
        arts = [art("old", BASE - timedelta(days=3)), art("new", BASE)]
        result = plan_retention(arts)
        self.assertEqual(result["keep"], ["new"])
        self.assertEqual(result["prune"], ["old"])
        self.assertEqual(result["reclaimed_bytes"], 10)

    def test_latest_floor_is_configurable(self) -> None:
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1)), art("c", BASE - timedelta(days=2))]
        result = plan_retention(arts, latest=2)
        self.assertEqual(result["keep"], ["a", "b"])
        self.assertEqual(result["prune"], ["c"])

    def test_latest_larger_than_input_keeps_everything(self) -> None:
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        result = plan_retention(arts, latest=10)
        self.assertEqual(result["keep"], ["a", "b"])
        self.assertEqual(result["prune"], [])
        self.assertEqual(result["reclaimed_bytes"], 0)

    def test_pinned_artifacts_are_always_kept(self) -> None:
        arts = [
            art("pinned-old", BASE - timedelta(days=400), size=100, pinned=True),
            art("new", BASE),
            art("old", BASE - timedelta(days=400, hours=1), size=7),
        ]
        result = plan_retention(arts, latest=1)
        self.assertEqual(result["keep"], ["new", "pinned-old"])
        self.assertEqual(result["prune"], ["old"])
        self.assertEqual(result["reclaimed_bytes"], 7)

    def test_pinned_default_is_false(self) -> None:
        arts = [art("new", BASE), {"name": "old", "created_at": BASE - timedelta(days=5), "size_bytes": 3}]
        result = plan_retention(arts, latest=1)
        self.assertEqual(result["prune"], ["old"])

    def test_pinned_artifact_never_reclaimed_even_with_zero_counts(self) -> None:
        arts = [
            art("p1", BASE - timedelta(days=1), size=5, pinned=True),
            art("p2", BASE - timedelta(days=2), size=6, pinned=True),
            art("x", BASE - timedelta(days=3), size=9),
        ]
        result = plan_retention(arts, latest=0)
        self.assertEqual(result["keep"], ["p1", "p2"])
        self.assertEqual(result["prune"], ["x"])
        self.assertEqual(result["reclaimed_bytes"], 9)

    def test_reclaimed_bytes_sums_only_pruned(self) -> None:
        arts = [
            art("a", BASE, size=1),
            art("b", BASE - timedelta(days=1), size=20),
            art("c", BASE - timedelta(days=2), size=300),
            art("d", BASE - timedelta(days=3), size=4000, pinned=True),
        ]
        result = plan_retention(arts, daily=1, latest=1)
        self.assertEqual(result["keep"], ["a", "d"])
        self.assertEqual(result["prune"], ["b", "c"])
        self.assertEqual(result["reclaimed_bytes"], 320)

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], hourly=3),
            {"keep": [], "prune": [], "reclaimed_bytes": 0},
        )

    def test_every_artifact_is_in_exactly_one_set(self) -> None:
        arts = [art(f"n{i}", BASE - timedelta(hours=i * 5), size=i) for i in range(20)]
        result = plan_retention(arts, hourly=2, daily=2, latest=1)
        self.assertEqual(sorted(result["keep"] + result["prune"]), sorted(a["name"] for a in arts))
        self.assertTrue(set(result["keep"]).isdisjoint(result["prune"]))


class TestValidation(unittest.TestCase):
    def test_negative_or_non_integer_counts_rejected(self) -> None:
        for kwargs in ({"hourly": -1}, {"daily": -1}, {"weekly": -1}, {"monthly": -1}, {"latest": -1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    plan_retention([], **kwargs)
        with self.assertRaises(TypeError):
            plan_retention([], daily=1.5)
        with self.assertRaises(TypeError):
            plan_retention([], weekly=True)

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))])

    def test_non_datetime_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([{"name": "a", "created_at": "2024-01-01", "size_bytes": 1}])

    def test_empty_or_non_string_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("   ", BASE)])
        with self.assertRaises(TypeError):
            plan_retention([{"name": 3, "created_at": BASE, "size_bytes": 1}])

    def test_duplicate_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE - timedelta(days=1))])

    def test_bad_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, size=-1)])
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, size=2.0)])

    def test_non_boolean_pinned_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, pinned="yes")])

    def test_non_sequence_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("abc")
        with self.assertRaises(TypeError):
            plan_retention(art("a", BASE))
        with self.assertRaises(TypeError):
            plan_retention([42])


class TestProtectionInvariant(unittest.TestCase):
    def test_pinned_and_latest_floor_never_pruned(self) -> None:
        arts = [
            art(f"n{i}", BASE - timedelta(hours=i * 7), size=i + 1, pinned=(i % 4 == 0))
            for i in range(30)
        ]
        result = plan_retention(arts, hourly=0, daily=0, weekly=0, monthly=0, latest=3)
        protected = {a["name"] for a in arts if a["pinned"]} | {"n0", "n1", "n2"}
        self.assertTrue(protected.isdisjoint(result["prune"]))
        self.assertTrue(protected.issubset(result["keep"]))
        expected_bytes = sum(a["size_bytes"] for a in arts if a["name"] in result["prune"])
        self.assertEqual(result["reclaimed_bytes"], expected_bytes)
