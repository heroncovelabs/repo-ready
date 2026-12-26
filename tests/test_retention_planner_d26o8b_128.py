import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_128 import RetentionPolicy, plan_retention

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


BASE = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)


class TestRetentionPlanner(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("a", BASE),
            art("b", BASE - timedelta(minutes=10)),
            art("c", BASE - timedelta(hours=1)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest=0))
        self.assertEqual(plan["keep"], ["a", "b"])
        self.assertEqual(plan["prune"], ["c"])
        self.assertEqual(plan["reasons"], {"a": ["hourly"], "b": ["hourly"]})

    def test_daily_bucket_boundary_is_utc_midnight(self) -> None:
        arts = [
            art("late", datetime(2024, 3, 10, 23, 59, tzinfo=UTC)),
            art("early", datetime(2024, 3, 10, 0, 1, tzinfo=UTC)),
            art("prev", datetime(2024, 3, 9, 23, 59, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, latest=0))
        self.assertEqual(plan["keep"], ["late", "prev"])
        self.assertEqual(plan["prune"], ["early"])

    def test_timezone_offsets_normalise_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        arts = [
            art("local", datetime(2024, 3, 10, 1, 30, tzinfo=plus_two)),  # 2024-03-09 23:30 UTC
            art("utc", datetime(2024, 3, 9, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, latest=0))
        self.assertEqual(plan["keep"], ["local"])
        self.assertEqual(plan["prune"], ["utc"])

    def test_iso_string_with_z_suffix_is_accepted(self) -> None:
        arts = [
            {"name": "x", "created_at": "2024-03-10T12:00:00Z", "size_bytes": 5},
            {"name": "y", "created_at": "2024-03-01T12:00:00+00:00", "size_bytes": 7},
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=1, latest=0))
        self.assertEqual(plan["keep"], ["x"])
        self.assertEqual(plan["prune"], ["y"])
        self.assertEqual(plan["reclaimed_bytes"], 7)

    def test_weekly_uses_iso_weeks(self) -> None:
        # 2024-03-10 (Sunday) and 2024-03-11 (Monday) are in different ISO weeks.
        arts = [
            art("mon", datetime(2024, 3, 11, 8, tzinfo=UTC)),
            art("sun", datetime(2024, 3, 10, 8, tzinfo=UTC)),
            art("sun_early", datetime(2024, 3, 10, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, latest=0))
        self.assertEqual(plan["keep"], ["mon", "sun"])
        self.assertEqual(plan["prune"], ["sun_early"])

    def test_monthly_bucket_boundary(self) -> None:
        arts = [
            art("mar", datetime(2024, 3, 31, 23, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 29, 23, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 1, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, latest=0))
        self.assertEqual(plan["keep"], ["mar", "feb"])
        self.assertEqual(plan["prune"], ["jan"])

    def test_latest_floor_kept_even_with_zero_counts(self) -> None:
        arts = [art("old", BASE - timedelta(days=400)), art("new", BASE)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(plan["keep"], ["new"])
        self.assertEqual(plan["reasons"], {"new": ["latest"]})
        self.assertEqual(plan["prune"], ["old"])

    def test_latest_zero_with_zero_counts_prunes_everything(self) -> None:
        arts = [art("a", BASE, size=3), art("b", BASE - timedelta(days=1), size=4)]
        plan = plan_retention(arts, RetentionPolicy(latest=0))
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["a", "b"])
        self.assertEqual(plan["reclaimed_bytes"], 7)
        self.assertEqual(plan["kept_bytes"], 0)

    def test_pinned_artifacts_are_never_pruned(self) -> None:
        arts = [
            art("new", BASE),
            art("old_pin", BASE - timedelta(days=900), size=100, pinned=True),
            art("old", BASE - timedelta(days=901), size=50),
        ]
        plan = plan_retention(arts, RetentionPolicy(latest=0))
        self.assertEqual(plan["keep"], ["old_pin"])
        self.assertEqual(plan["prune"], ["new", "old"])
        self.assertEqual(plan["reasons"], {"old_pin": ["pinned"]})
        self.assertNotIn("old_pin", plan["prune"])

    def test_reclaimed_and_kept_bytes_sum_all_sizes(self) -> None:
        arts = [
            art("a", BASE, size=100),
            art("b", BASE - timedelta(minutes=5), size=200),
            art("c", BASE - timedelta(days=5), size=400),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, latest=0))
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["reclaimed_bytes"], 600)
        self.assertEqual(plan["kept_bytes"], 100)

    def test_protected_artifacts_never_marked_for_deletion(self) -> None:
        arts = [
            art(f"h{i}", BASE - timedelta(hours=i), size=1, pinned=(i % 3 == 0))
            for i in range(12)
        ]
        arts.append(art("ancient", BASE - timedelta(days=3650), size=1))
        plan = plan_retention(arts, RetentionPolicy(hourly=2, latest=2))
        protected = {"h0", "h1", "h3", "h6", "h9"}
        self.assertTrue(protected.isdisjoint(plan["prune"]))
        self.assertTrue(protected <= set(plan["keep"]))
        self.assertEqual(plan["reclaimed_bytes"], len(plan["prune"]))
        self.assertEqual(set(plan["keep"]) | set(plan["prune"]), {a["name"] for a in arts})

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(
            plan,
            {"keep": [], "prune": [], "reclaimed_bytes": 0, "kept_bytes": 0, "reasons": {}},
        )

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([{"name": "n", "created_at": datetime(2024, 1, 1), "size_bytes": 1}])

    def test_rejects_malformed_inputs(self) -> None:
        good = {"name": "n", "created_at": "2024-01-01T00:00:00+00:00", "size_bytes": 1}
        with self.assertRaises(ValueError):
            plan_retention([{**good, "created_at": "not a date"}])
        with self.assertRaises(ValueError):
            plan_retention([{**good, "name": "  "}])
        with self.assertRaises(ValueError):
            plan_retention([good, dict(good)])
        with self.assertRaises(ValueError):
            plan_retention([{**good, "size_bytes": -1}])
        with self.assertRaises(TypeError):
            plan_retention([{**good, "size_bytes": "1"}])
        with self.assertRaises(TypeError):
            plan_retention([{**good, "pinned": "yes"}])
        with self.assertRaises(TypeError):
            plan_retention(["not a mapping"])

    def test_rejects_invalid_policy(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(TypeError):
            RetentionPolicy(weekly=True)


if __name__ == "__main__":
    unittest.main()
