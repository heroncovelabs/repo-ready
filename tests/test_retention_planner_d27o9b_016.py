import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_016 import plan_retention

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


class TestPlanRetention(unittest.TestCase):
    def test_latest_floor_kept_with_zero_counts(self) -> None:
        arts = [
            art("a", BASE - timedelta(days=3), 5),
            art("b", BASE - timedelta(days=2), 7),
            art("c", BASE - timedelta(days=1), 11),
        ]
        plan = plan_retention(arts, latest=2)
        self.assertEqual(plan["keep"], ["c", "b"])
        self.assertEqual(plan["prune"], ["a"])
        self.assertEqual(plan["reasons"], {"c": ["latest"], "b": ["latest"]})
        self.assertEqual(plan["reclaimed_bytes"], 5)
        self.assertEqual(plan["kept_bytes"], 18)
        self.assertEqual(plan["total_bytes"], 23)

    def test_zero_latest_and_zero_counts_prune_everything(self) -> None:
        arts = [art("a", BASE, 4), art("b", BASE - timedelta(hours=1), 6)]
        plan = plan_retention(arts, latest=0)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["a", "b"])
        self.assertEqual(plan["reclaimed_bytes"], 10)
        self.assertEqual(plan["kept_bytes"], 0)

    def test_pinned_artifact_survives_zero_counts(self) -> None:
        arts = [
            art("old", BASE - timedelta(days=400), 100, pinned=True),
            art("new", BASE, 1),
        ]
        plan = plan_retention(arts, latest=0)
        self.assertEqual(plan["keep"], ["old"])
        self.assertEqual(plan["prune"], ["new"])
        self.assertEqual(plan["reasons"], {"old": ["pinned"]})
        self.assertEqual(plan["reclaimed_bytes"], 1)

    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("h10a", datetime(2024, 3, 15, 10, 5, tzinfo=UTC)),
            art("h10b", datetime(2024, 3, 15, 10, 50, tzinfo=UTC)),
            art("h09", datetime(2024, 3, 15, 9, 59, tzinfo=UTC)),
            art("h08", datetime(2024, 3, 15, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, hourly=2, latest=0)
        self.assertEqual(plan["keep"], ["h10b", "h09"])
        self.assertEqual(plan["prune"], ["h10a", "h08"])
        self.assertEqual(plan["reasons"], {"h10b": ["hourly"], "h09": ["hourly"]})

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        arts = [
            art("d15", datetime(2024, 3, 15, 0, 0, tzinfo=UTC)),
            art("d14", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC)),
            art("d13", datetime(2024, 3, 13, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=2, latest=0)
        self.assertEqual(plan["keep"], ["d15", "d14"])
        self.assertEqual(plan["prune"], ["d13"])

    def test_timezone_aware_offsets_converted_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 on 2024-03-15 at +02:00 is 23:30 on 2024-03-14 UTC, so it
        # belongs to the UTC day of 14 March, not 15 March.
        arts = [
            art("day15", datetime(2024, 3, 15, 10, 0, tzinfo=UTC)),
            art("local", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two)),
            art("utc14", datetime(2024, 3, 14, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=2, latest=0)
        self.assertEqual(plan["keep"], ["day15", "local"])
        self.assertEqual(plan["prune"], ["utc14"])
        self.assertEqual(plan["reasons"]["local"], ["daily"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        # 2024-03-10 is a Sunday (ISO week 10); 2024-03-11 is Monday (week 11).
        arts = [
            art("mon11", datetime(2024, 3, 11, 0, 0, tzinfo=UTC)),
            art("sun10", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
            art("mon04", datetime(2024, 3, 4, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, weekly=2, latest=0)
        self.assertEqual(plan["keep"], ["mon11", "sun10"])
        self.assertEqual(plan["prune"], ["mon04"])
        self.assertEqual(plan["reasons"]["sun10"], ["weekly"])

    def test_monthly_keeps_newest_of_each_month(self) -> None:
        arts = [
            art("jan31", datetime(2024, 1, 31, 23, 59, tzinfo=UTC), 1),
            art("feb01", datetime(2024, 2, 1, 0, 0, tzinfo=UTC), 2),
            art("feb20", datetime(2024, 2, 20, 0, 0, tzinfo=UTC), 4),
            art("jan02", datetime(2024, 1, 2, 0, 0, tzinfo=UTC), 8),
        ]
        plan = plan_retention(arts, monthly=2, latest=0)
        self.assertEqual(plan["keep"], ["feb20", "jan31"])
        self.assertEqual(plan["prune"], ["feb01", "jan02"])
        self.assertEqual(plan["reclaimed_bytes"], 10)

    def test_reasons_union_across_rules(self) -> None:
        arts = [
            art("newest", BASE, 3),
            art("older", BASE - timedelta(days=1), 2),
        ]
        plan = plan_retention(arts, hourly=1, daily=2, weekly=1, monthly=1, latest=1)
        self.assertEqual(plan["keep"], ["newest", "older"])
        self.assertEqual(
            plan["reasons"]["newest"], ["daily", "hourly", "latest", "monthly", "weekly"]
        )
        self.assertEqual(plan["reasons"]["older"], ["daily"])

    def test_pinned_overrides_counts_and_is_reported(self) -> None:
        arts = [
            art("pinned-old", BASE - timedelta(days=90), 50, pinned=True),
            art("new", BASE, 5),
            art("mid", BASE - timedelta(days=30), 7),
        ]
        plan = plan_retention(arts, daily=1, latest=0)
        self.assertEqual(plan["keep"], ["new", "pinned-old"])
        self.assertEqual(plan["prune"], ["mid"])
        self.assertEqual(plan["reasons"]["pinned-old"], ["pinned"])
        self.assertEqual(plan["reclaimed_bytes"], 7)

    def test_pinned_artifact_never_in_prune(self) -> None:
        arts = [art(f"p{i}", BASE - timedelta(hours=i), 1, pinned=(i % 2 == 0)) for i in range(10)]
        plan = plan_retention(arts, hourly=1, daily=1, weekly=1, monthly=1, latest=1)
        pinned = {a["name"] for a in arts if a["pinned"]}
        self.assertTrue(pinned.isdisjoint(plan["prune"]))
        self.assertTrue(pinned.issubset(plan["keep"]))

    def test_byte_accounting_matches_partition(self) -> None:
        arts = [
            art("a", BASE, 13),
            art("b", BASE - timedelta(days=1), 21),
            art("c", BASE - timedelta(days=2), 34, pinned=True),
            art("d", BASE - timedelta(days=3), 55),
        ]
        plan = plan_retention(arts, daily=1, latest=1)
        self.assertEqual(plan["keep"], ["a", "c"])
        self.assertEqual(plan["prune"], ["b", "d"])
        self.assertEqual(plan["kept_bytes"], 47)
        self.assertEqual(plan["reclaimed_bytes"], 76)
        self.assertEqual(plan["kept_bytes"] + plan["reclaimed_bytes"], plan["total_bytes"])

    def test_latest_larger_than_artifact_count_keeps_all(self) -> None:
        arts = [art("only", BASE, 9)]
        plan = plan_retention(arts, latest=5)
        self.assertEqual(plan["keep"], ["only"])
        self.assertEqual(plan["prune"], [])
        self.assertEqual(plan["reclaimed_bytes"], 0)

    def test_weekly_bucket_across_iso_year_boundary(self) -> None:
        # 2024-12-30 (Monday) starts ISO week 1 of 2025, so it shares a
        # bucket with 2025-01-03 but not with 2024-12-29 (ISO week 52 of 2024).
        arts = [
            art("jan03", datetime(2025, 1, 3, 8, 0, tzinfo=UTC)),
            art("dec30", datetime(2024, 12, 30, 8, 0, tzinfo=UTC)),
            art("dec29", datetime(2024, 12, 29, 20, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, weekly=1, latest=0)
        self.assertEqual(plan["keep"], ["jan03"])
        self.assertEqual(plan["prune"], ["dec30", "dec29"])

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], hourly=3, latest=2),
            {
                "keep": [],
                "prune": [],
                "reasons": {},
                "kept_bytes": 0,
                "reclaimed_bytes": 0,
                "total_bytes": 0,
            },
        )

    def test_input_order_does_not_matter(self) -> None:
        arts = [
            art("x", BASE - timedelta(days=2), 1),
            art("y", BASE, 2),
            art("z", BASE - timedelta(days=1), 3),
        ]
        self.assertEqual(
            plan_retention(arts, daily=2, latest=0),
            plan_retention(list(reversed(arts)), daily=2, latest=0),
        )

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))], latest=1)

    def test_rejects_non_datetime_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", "2024-01-01T00:00:00Z")], latest=1)

    def test_rejects_negative_or_bool_counts(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([], hourly=-1)
        with self.assertRaises(TypeError):
            plan_retention([], daily=True)
        with self.assertRaises(TypeError):
            plan_retention([], latest=1.5)

    def test_rejects_bad_artifact_fields(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("", BASE)])
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, -1)])
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, 1.0)])
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, 1, pinned="yes")])
        with self.assertRaises(ValueError):
            plan_retention([{"name": "a", "created_at": BASE}])

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE - timedelta(days=1))])

    def test_rejects_invalid_container(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("abc")
        with self.assertRaises(TypeError):
            plan_retention([42])


if __name__ == "__main__":
    unittest.main()
