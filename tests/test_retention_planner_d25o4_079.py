import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o4_079 import plan_retention

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name: str, created: datetime, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "created_at": created, "size_bytes": size, "pinned": pinned}


class TestRetentionPlanner(unittest.TestCase):
    def test_zero_counts_prune_everything_without_floor(self) -> None:
        plan = plan_retention([art("a", BASE, 5), art("b", BASE - timedelta(days=1), 7)])
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["a", "b"])
        self.assertEqual(plan["reclaimed_bytes"], 12)
        self.assertEqual(plan["reasons"], {})

    def test_latest_floor_keeps_newest_even_with_zero_counts(self) -> None:
        arts = [art("old", BASE - timedelta(days=2), 3), art("new", BASE, 4), art("mid", BASE - timedelta(days=1), 5)]
        plan = plan_retention(arts, latest=2)
        self.assertEqual(plan["keep"], ["new", "mid"])
        self.assertEqual(plan["prune"], ["old"])
        self.assertEqual(plan["reclaimed_bytes"], 3)
        self.assertEqual(plan["reasons"]["new"], ["latest"])

    def test_pinned_artifact_is_always_kept(self) -> None:
        arts = [art("pin", BASE - timedelta(days=400), 9, pinned=True), art("x", BASE, 2)]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], ["pin"])
        self.assertEqual(plan["prune"], ["x"])
        self.assertEqual(plan["reclaimed_bytes"], 2)
        self.assertEqual(plan["reasons"], {"pin": ["pinned"]})

    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("h12a", datetime(2024, 3, 15, 12, 10, tzinfo=UTC)),
            art("h12b", datetime(2024, 3, 15, 12, 50, tzinfo=UTC)),
            art("h11", datetime(2024, 3, 15, 11, 30, tzinfo=UTC)),
            art("h09", datetime(2024, 3, 15, 9, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, hourly=2)
        self.assertEqual(plan["keep"], ["h12b", "h11"])
        self.assertEqual(plan["prune"], ["h12a", "h09"])

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        arts = [
            art("d15", datetime(2024, 3, 15, 0, 0, tzinfo=UTC)),
            art("d14late", datetime(2024, 3, 14, 23, 59, tzinfo=UTC)),
            art("d14early", datetime(2024, 3, 14, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=2)
        self.assertEqual(plan["keep"], ["d15", "d14late"])
        self.assertEqual(plan["prune"], ["d14early"])

    def test_timezone_aware_offsets_are_normalized_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        arts = [
            art("local", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two)),
            art("utc", datetime(2024, 3, 14, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=1)
        self.assertEqual(plan["keep"], ["local"])
        self.assertEqual(plan["prune"], ["utc"])

    def test_weekly_and_monthly_buckets(self) -> None:
        arts = [
            art("mar15", datetime(2024, 3, 15, 8, tzinfo=UTC)),
            art("mar11", datetime(2024, 3, 11, 8, tzinfo=UTC)),
            art("mar04", datetime(2024, 3, 4, 8, tzinfo=UTC)),
            art("feb20", datetime(2024, 2, 20, 8, tzinfo=UTC)),
        ]
        weekly = plan_retention(arts, weekly=2)
        self.assertEqual(weekly["keep"], ["mar15", "mar04"])
        monthly = plan_retention(arts, monthly=2)
        self.assertEqual(monthly["keep"], ["mar15", "feb20"])
        self.assertEqual(monthly["reasons"]["feb20"], ["monthly"])

    def test_reclaimed_bytes_and_no_pinned_pruned(self) -> None:
        arts = [
            art("p", BASE - timedelta(days=30), 100, pinned=True),
            art("a", BASE, 1),
            art("b", BASE - timedelta(hours=1), 20),
            art("c", BASE - timedelta(days=3), 300),
        ]
        plan = plan_retention(arts, daily=1, latest=1)
        self.assertNotIn("p", plan["prune"])
        self.assertEqual(plan["prune"], ["b", "c"])
        self.assertEqual(plan["reclaimed_bytes"], 320)

    def test_protected_artifacts_never_pruned(self) -> None:
        arts = [
            art("pin_old", BASE - timedelta(days=90), 50, pinned=True),
            art("floor1", BASE, 1),
            art("floor2", BASE - timedelta(days=1), 2),
            art("gone", BASE - timedelta(days=2), 4),
        ]
        plan = plan_retention(arts, latest=2)
        self.assertEqual(plan["keep"], ["floor1", "floor2", "pin_old"])
        self.assertEqual(plan["prune"], ["gone"])
        self.assertEqual(plan["reclaimed_bytes"], 4)
        self.assertFalse(set(plan["keep"]) & set(plan["prune"]))

    def test_input_order_does_not_change_result(self) -> None:
        arts = [art("a", BASE, 1), art("b", BASE - timedelta(days=1), 2), art("c", BASE - timedelta(days=2), 4)]
        self.assertEqual(plan_retention(arts, daily=2), plan_retention(list(reversed(arts)), daily=2))

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], daily=3),
            {"keep": [], "prune": [], "reclaimed_bytes": 0, "reasons": {}},
        )

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("n", datetime(2024, 1, 1))])

    def test_rejects_bad_counts(self) -> None:
        for kwargs in ({"daily": -1}, {"latest": True}, {"monthly": 1.5}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    plan_retention([], **kwargs)

    def test_rejects_duplicate_and_bad_artifacts(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE)])
        with self.assertRaises(ValueError):
            plan_retention([art(" ", BASE)])
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, size=-1)])
        with self.assertRaises(TypeError):
            plan_retention("nope")
        with self.assertRaises(TypeError):
            plan_retention([art("a", "2024-01-01")])


if __name__ == "__main__":
    unittest.main()
