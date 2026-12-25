import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o3_116 import DEFAULT_POLICY, plan_retention

NONE = {"hourly": 0, "daily": 0, "weekly": 0, "monthly": 0, "latest": 0}


def art(name: str, when: str, size: int = 1, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


class TestPlanRetention(unittest.TestCase):
    def test_hourly_keeps_newest_per_utc_hour(self) -> None:
        result = plan_retention(
            [
                art("a", "2024-03-10T12:00:00+00:00", 10),
                art("b", "2024-03-10T12:59:59Z", 20),
                art("c", "2024-03-10T11:30:00+00:00", 30),
                art("d", "2024-03-10T10:00:00-01:00", 40),
            ],
            {**NONE, "hourly": 2},
        )
        self.assertEqual(result["keep"], ["b", "c"])
        self.assertEqual(result["prune"], ["a", "d"])
        self.assertEqual(result["reclaimed_bytes"], 50)
        self.assertEqual(result["kept_bytes"], 50)
        self.assertEqual(result["reasons"], {"b": ["hourly"], "c": ["hourly"]})

    def test_hourly_count_limits_number_of_buckets(self) -> None:
        result = plan_retention(
            [
                art("h1", "2024-03-10T12:10:00Z"),
                art("h2", "2024-03-10T11:10:00Z"),
                art("h3", "2024-03-10T10:10:00Z"),
            ],
            {**NONE, "hourly": 1},
        )
        self.assertEqual(result["keep"], ["h1"])
        self.assertEqual(result["prune"], ["h2", "h3"])

    def test_daily_uses_utc_day_boundary(self) -> None:
        # 2024-03-10 23:30 at UTC-05:00 is 2024-03-11 04:30 UTC.
        result = plan_retention(
            [
                art("tz", "2024-03-10T23:30:00-05:00"),
                art("early", "2024-03-11T01:00:00Z"),
                art("prev", "2024-03-10T23:59:59Z"),
            ],
            {**NONE, "daily": 2},
        )
        self.assertEqual(result["keep"], ["tz", "prev"])
        self.assertEqual(result["prune"], ["early"])

    def test_weekly_uses_iso_week_boundary(self) -> None:
        # 2024-03-10 is a Sunday (ISO week 10); 2024-03-11 starts week 11.
        result = plan_retention(
            [
                art("mon11", "2024-03-11T00:00:00Z"),
                art("sun10", "2024-03-10T23:59:00Z"),
                art("mon04", "2024-03-04T00:00:00Z"),
            ],
            {**NONE, "weekly": 2},
        )
        self.assertEqual(result["keep"], ["mon11", "sun10"])
        self.assertEqual(result["prune"], ["mon04"])

    def test_monthly_keeps_newest_per_calendar_month(self) -> None:
        result = plan_retention(
            [
                art("jan31", "2024-01-31T23:00:00Z"),
                art("feb01", "2024-02-01T00:30:00Z"),
                art("feb15", "2024-02-15T08:00:00Z"),
            ],
            {**NONE, "monthly": 2},
        )
        self.assertEqual(result["keep"], ["feb15", "jan31"])
        self.assertEqual(result["prune"], ["feb01"])

    def test_latest_floor_survives_zero_counts(self) -> None:
        result = plan_retention(
            [
                art("old", "2023-01-01T00:00:00Z", 5),
                art("mid", "2023-06-01T00:00:00Z", 6),
                art("new", "2024-01-01T00:00:00Z", 7),
                art("newer", "2024-02-01T00:00:00Z", 8),
            ],
            {**NONE, "latest": 2},
        )
        self.assertEqual(result["keep"], ["newer", "new"])
        self.assertEqual(result["prune"], ["mid", "old"])
        self.assertEqual(result["reasons"], {"newer": ["latest"], "new": ["latest"]})

    def test_default_policy_keeps_latest_three_when_unspecified(self) -> None:
        result = plan_retention(
            [art(f"n{i}", f"2024-03-0{i}T00:00:00Z", 1) for i in range(1, 6)],
            {"hourly": 0, "daily": 0, "weekly": 0, "monthly": 0},
        )
        self.assertEqual(DEFAULT_POLICY["latest"], 3)
        self.assertEqual(result["keep"], ["n5", "n4", "n3"])
        self.assertEqual(result["prune"], ["n2", "n1"])

    def test_pinned_artifact_kept_even_with_zero_counts(self) -> None:
        result = plan_retention(
            [
                art("pin", "2020-01-01T00:00:00Z", 100, pinned=True),
                art("loose", "2024-01-01T00:00:00Z", 5),
            ],
            NONE,
        )
        self.assertEqual(result["keep"], ["pin"])
        self.assertEqual(result["prune"], ["loose"])
        self.assertEqual(result["reasons"], {"pin": ["pinned"]})
        self.assertEqual(result["reclaimed_bytes"], 5)
        self.assertEqual(result["kept_bytes"], 100)

    def test_pinned_artifact_never_pruned_when_buckets_are_full(self) -> None:
        result = plan_retention(
            [
                art("pin", "2024-03-10T10:00:00Z", 9, pinned=True),
                art("newer", "2024-03-10T12:00:00Z", 1),
            ],
            {**NONE, "hourly": 1},
        )
        self.assertEqual(result["keep"], ["newer", "pin"])
        self.assertEqual(result["prune"], [])
        self.assertEqual(result["reasons"]["pin"], ["pinned"])

    def test_reclaimed_bytes_sum_pruned_sizes_only(self) -> None:
        result = plan_retention(
            [
                art("a", "2024-03-10T12:00:00Z", 1000),
                art("b", "2024-03-10T11:00:00Z", 250),
                art("c", "2024-03-09T11:00:00Z", 7),
            ],
            {**NONE, "daily": 1},
        )
        self.assertEqual(result["keep"], ["a"])
        self.assertEqual(result["prune"], ["b", "c"])
        self.assertEqual(result["reclaimed_bytes"], 257)
        self.assertEqual(result["kept_bytes"], 1000)

    def test_kept_and_pruned_sets_are_disjoint_and_complete(self) -> None:
        items = [art(f"x{i}", f"2024-03-{i + 1:02d}T00:00:00Z", i + 1) for i in range(10)]
        result = plan_retention(items, {**NONE, "daily": 3, "latest": 1})
        self.assertFalse(set(result["keep"]) & set(result["prune"]))
        self.assertEqual(len(result["keep"]) + len(result["prune"]), 10)
        self.assertEqual(result["keep"], ["x9", "x8", "x7"])

    def test_no_pinned_or_latest_artifact_is_ever_pruned(self) -> None:
        items = [
            art(f"p{i}", f"2024-03-10T{i:02d}:00:00Z", i + 1, pinned=i % 4 == 0)
            for i in range(20)
        ]
        result = plan_retention(items, {**NONE, "hourly": 1, "daily": 1, "latest": 2})
        pinned = {item["name"] for item in items if item["pinned"]}
        newest_two = {"p19", "p18"}
        self.assertFalse(pinned & set(result["prune"]))
        self.assertFalse(newest_two & set(result["prune"]))
        self.assertEqual(
            result["reclaimed_bytes"], sum(i + 1 for i in range(20) if f"p{i}" in result["prune"])
        )

    def test_empty_input_returns_empty_plan(self) -> None:
        self.assertEqual(
            plan_retention([]),
            {"keep": [], "prune": [], "reclaimed_bytes": 0, "kept_bytes": 0, "reasons": {}},
        )

    def test_accepts_aware_datetime_objects(self) -> None:
        when = datetime(2024, 3, 10, 12, 0, tzinfo=timezone(timedelta(hours=2)))
        result = plan_retention([{"name": "d", "created_at": when, "size_bytes": 3}], NONE)
        self.assertEqual(result["prune"], ["d"])
        self.assertEqual(result["reclaimed_bytes"], 3)

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("n", "2024-03-10T12:00:00")])

    def test_rejects_unparseable_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("n", "not-a-date")])

    def test_rejects_duplicate_and_empty_names(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", "2024-03-10T12:00:00Z"), art("a", "2024-03-11T12:00:00Z")])
        with self.assertRaises(ValueError):
            plan_retention([art("  ", "2024-03-10T12:00:00Z")])

    def test_rejects_negative_or_non_integer_size(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", "2024-03-10T12:00:00Z", -1)])
        with self.assertRaises(TypeError):
            plan_retention([art("a", "2024-03-10T12:00:00Z", 1.5)])

    def test_rejects_malformed_artifacts_and_pin_flag(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["not a mapping"])
        with self.assertRaises(TypeError):
            plan_retention([art("a", "2024-03-10T12:00:00Z", pinned="yes")])
        with self.assertRaises(TypeError):
            plan_retention("artifacts")

    def test_rejects_invalid_policy(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([], {"hourly": -1})
        with self.assertRaises(TypeError):
            plan_retention([], {"daily": True})
        with self.assertRaises(ValueError):
            plan_retention([], {"yearly": 1})
        with self.assertRaises(TypeError):
            plan_retention([], ["daily"])


if __name__ == "__main__":
    unittest.main()
