import datetime as dt
import unittest

from repo_ready.retention_planner_d25o5_064 import plan_retention

UTC = dt.timezone.utc


def art(name: str, created: str, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "created": created, "size_bytes": size, "pinned": pinned}


class TestPlanRetention(unittest.TestCase):
    def test_latest_floor_keeps_newest_even_with_zero_counts(self) -> None:
        arts = [
            art("a", "2024-01-01T00:00:00Z", 5),
            art("b", "2024-01-02T00:00:00Z", 7),
            art("c", "2024-01-03T00:00:00Z", 11),
        ]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], ["c"])
        self.assertEqual(plan["prune"], ["b", "a"])
        self.assertEqual(plan["reclaimed_bytes"], 12)
        self.assertEqual(plan["kept_bytes"], 11)

    def test_latest_zero_and_zero_counts_prunes_everything(self) -> None:
        arts = [art("a", "2024-01-01T00:00:00Z", 5), art("b", "2024-01-02T00:00:00Z", 7)]
        plan = plan_retention(arts, latest=0)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["b", "a"])
        self.assertEqual(plan["reclaimed_bytes"], 12)

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([]),
            {"keep": [], "prune": [], "reclaimed_bytes": 0, "kept_bytes": 0},
        )

    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("h10a", "2024-03-01T10:05:00Z"),
            art("h10b", "2024-03-01T10:45:00Z"),
            art("h09", "2024-03-01T09:30:00Z"),
            art("h08", "2024-03-01T08:00:00Z"),
        ]
        plan = plan_retention(arts, hourly=2, latest=0)
        self.assertEqual(plan["keep"], ["h10b", "h09"])
        self.assertEqual(plan["prune"], ["h10a", "h08"])

    def test_daily_bucket_boundary_is_utc_midnight(self) -> None:
        arts = [
            art("d1-late", "2024-03-01T23:59:59Z"),
            art("d2-early", "2024-03-02T00:00:00Z"),
            art("d2-late", "2024-03-02T23:00:00Z"),
        ]
        plan = plan_retention(arts, daily=2, latest=0)
        self.assertEqual(plan["keep"], ["d2-late", "d1-late"])
        self.assertEqual(plan["prune"], ["d2-early"])

    def test_timezone_offsets_are_converted_to_utc_before_bucketing(self) -> None:
        # 2024-03-02T01:00+02:00 is 2024-03-01T23:00Z, the same UTC day as the 22:00Z artifact.
        arts = [
            art("x", "2024-03-01T22:00:00+00:00"),
            art("y", "2024-03-02T01:00:00+02:00"),
        ]
        plan = plan_retention(arts, daily=1, latest=0)
        self.assertEqual(plan["keep"], ["y"])
        self.assertEqual(plan["prune"], ["x"])

    def test_datetime_objects_are_accepted(self) -> None:
        arts = [
            {"name": "p", "created": dt.datetime(2024, 5, 1, 12, tzinfo=UTC), "size_bytes": 3},
            {"name": "q", "created": dt.datetime(2024, 5, 1, 8, tzinfo=UTC), "size_bytes": 4},
        ]
        plan = plan_retention(arts, daily=1, latest=0)
        self.assertEqual(plan["keep"], ["p"])
        self.assertEqual(plan["prune"], ["q"])

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2024-03-03 is a Sunday (ISO week 9); 2024-03-04 is Monday (ISO week 10).
        arts = [
            art("w9", "2024-03-03T12:00:00Z"),
            art("w9-early", "2024-02-26T12:00:00Z"),
            art("w10", "2024-03-04T12:00:00Z"),
        ]
        plan = plan_retention(arts, weekly=2, latest=0)
        self.assertEqual(plan["keep"], ["w10", "w9"])
        self.assertEqual(plan["prune"], ["w9-early"])

    def test_weekly_bucket_crosses_calendar_year_boundary(self) -> None:
        # 2024-12-30 (Mon) to 2025-01-05 (Sun) is ISO week 2025-W01; 2024-12-29 is 2024-W52.
        arts = [
            art("w52", "2024-12-29T23:59:59Z"),
            art("w01-first", "2024-12-30T00:00:00Z"),
            art("w01-last", "2025-01-05T23:00:00Z"),
        ]
        plan = plan_retention(arts, weekly=2, latest=0)
        self.assertEqual(plan["keep"], ["w01-last", "w52"])
        self.assertEqual(plan["prune"], ["w01-first"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        arts = [
            art("jan-1", "2024-01-01T00:00:00Z"),
            art("jan-31", "2024-01-31T23:59:59Z"),
            art("feb", "2024-02-10T00:00:00Z"),
            art("dec", "2023-12-31T23:59:59Z"),
        ]
        plan = plan_retention(arts, monthly=2, latest=0)
        self.assertEqual(plan["keep"], ["feb", "jan-31"])
        self.assertEqual(plan["prune"], ["jan-1", "dec"])

    def test_buckets_union_across_granularities(self) -> None:
        arts = [
            art("new", "2024-06-15T10:00:00Z", 1),
            art("same-day-old", "2024-06-15T02:00:00Z", 2),
            art("prev-day", "2024-06-14T10:00:00Z", 4),
            art("old-month", "2024-02-01T00:00:00Z", 8),
        ]
        plan = plan_retention(arts, hourly=0, daily=2, monthly=2, latest=1)
        self.assertEqual(plan["keep"], ["new", "prev-day", "old-month"])
        self.assertEqual(plan["prune"], ["same-day-old"])
        self.assertEqual(plan["reclaimed_bytes"], 2)
        self.assertEqual(plan["kept_bytes"], 13)

    def test_pinned_artifacts_are_always_kept(self) -> None:
        arts = [
            art("old-pinned", "2023-01-01T00:00:00Z", 100, pinned=True),
            art("mid", "2024-01-02T00:00:00Z", 1),
            art("new", "2024-01-03T00:00:00Z", 2),
        ]
        plan = plan_retention(arts, latest=0)
        self.assertEqual(plan["keep"], ["old-pinned"])
        self.assertEqual(plan["prune"], ["new", "mid"])
        self.assertEqual(plan["reclaimed_bytes"], 3)
        self.assertEqual(plan["kept_bytes"], 100)

    def test_pinned_flag_defaults_to_false(self) -> None:
        arts = [{"name": "a", "created": "2024-01-01T00:00:00Z", "size_bytes": 9}]
        plan = plan_retention(arts, latest=0)
        self.assertEqual(plan["prune"], ["a"])

    def test_reclaimed_and_kept_bytes_cover_all_artifacts(self) -> None:
        arts = [
            art("a", "2024-01-01T00:00:00Z", 1000),
            art("b", "2024-01-02T00:00:00Z", 20),
            art("c", "2024-01-03T00:00:00Z", 300),
        ]
        plan = plan_retention(arts, latest=1)
        self.assertEqual(plan["kept_bytes"], 300)
        self.assertEqual(plan["reclaimed_bytes"], 1020)
        self.assertEqual(plan["kept_bytes"] + plan["reclaimed_bytes"], 1320)
        self.assertTrue(set(plan["keep"]).isdisjoint(plan["prune"]))

    def test_pinned_and_protected_never_pruned(self) -> None:
        arts = [art(f"n{i}", f"2024-01-{i + 1:02d}T00:00:00Z", pinned=(i % 3 == 0)) for i in range(9)]
        plan = plan_retention(arts, hourly=0, daily=0, weekly=0, monthly=0, latest=2)
        pinned_names = {a["name"] for a in arts if a["pinned"]}
        self.assertTrue(pinned_names.isdisjoint(plan["prune"]))
        self.assertIn("n8", plan["keep"])
        self.assertIn("n7", plan["keep"])

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(
                [art("a", "2024-01-01T00:00:00Z"), art("a", "2024-01-02T00:00:00Z")]
            )

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", "2024-01-01T00:00:00")])

    def test_invalid_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", "yesterday")])

    def test_bad_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([], daily=-1)
        with self.assertRaises(TypeError):
            plan_retention([], weekly=1.5)
        with self.assertRaises(TypeError):
            plan_retention([], monthly=True)

    def test_bad_artifacts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("nope")
        with self.assertRaises(TypeError):
            plan_retention(["not a mapping"])
        with self.assertRaises(ValueError):
            plan_retention([{"name": " ", "created": "2024-01-01T00:00:00Z", "size_bytes": 1}])
        with self.assertRaises(ValueError):
            plan_retention([art("a", "2024-01-01T00:00:00Z", -1)])
        with self.assertRaises(TypeError):
            plan_retention([art("a", "2024-01-01T00:00:00Z", 1, pinned="yes")])


if __name__ == "__main__":
    unittest.main()
