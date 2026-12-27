import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_078 import RetentionPolicy, plan_retention

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "timestamp": ts, "size_bytes": size, "pinned": pinned}


class TestRetentionPlanner(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
        items = [
            art("a", base + timedelta(minutes=50)),
            art("b", base + timedelta(minutes=10)),
            art("c", base - timedelta(hours=1, minutes=5)),
            art("d", base - timedelta(hours=2)),
        ]
        plan = plan_retention(items, RetentionPolicy(hourly=2))
        self.assertEqual(plan["keep"], ["a", "c"])
        self.assertEqual(plan["prune"], ["b", "d"])
        self.assertEqual(plan["reclaimed_bytes"], 20)
        self.assertEqual(plan["reasons"], {"a": ["hourly"], "c": ["hourly"]})

    def test_daily_bucket_boundary_at_utc_midnight(self) -> None:
        items = [
            art("late", datetime(2024, 3, 10, 23, 59, 59, tzinfo=UTC)),
            art("early", datetime(2024, 3, 10, 0, 0, 0, tzinfo=UTC)),
            art("prev", datetime(2024, 3, 9, 23, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2))
        self.assertEqual(plan["keep"], ["late", "prev"])
        self.assertEqual(plan["prune"], ["early"])

    def test_timezone_aware_non_utc_is_normalised(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2024-03-10 01:30 at +02:00 is 2024-03-09 23:30 UTC.
        items = [
            art("x", datetime(2024, 3, 10, 1, 30, tzinfo=plus_two)),
            art("y", datetime(2024, 3, 9, 22, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1))
        self.assertEqual(plan["keep"], ["x"])
        self.assertEqual(plan["prune"], ["y"])

    def test_weekly_bucket_starts_monday(self) -> None:
        sunday = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)  # Sunday, week of 4 Mar
        monday = datetime(2024, 3, 11, 0, 30, tzinfo=UTC)  # Monday, week of 11 Mar
        items = [
            art("sun", sunday),
            art("mon", monday),
            art("older", datetime(2024, 3, 4, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(weekly=2))
        self.assertEqual(plan["keep"], ["mon", "sun"])
        self.assertEqual(plan["prune"], ["older"])

    def test_monthly_and_year_boundary(self) -> None:
        items = [
            art("jan", datetime(2025, 1, 2, tzinfo=UTC)),
            art("dec", datetime(2024, 12, 31, 23, 0, tzinfo=UTC)),
            art("dec-early", datetime(2024, 12, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(monthly=2))
        self.assertEqual(plan["keep"], ["jan", "dec"])
        self.assertEqual(plan["prune"], ["dec-early"])

    def test_zero_policy_prunes_everything_and_reclaims_all(self) -> None:
        items = [art("a", datetime(2024, 1, 1, tzinfo=UTC), 5), art("b", datetime(2024, 1, 2, tzinfo=UTC), 7)]
        plan = plan_retention(items)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["b", "a"])
        self.assertEqual(plan["reclaimed_bytes"], 12)
        self.assertEqual(plan["reasons"], {})

    def test_min_latest_floor_protects_even_with_zero_counts(self) -> None:
        items = [
            art("n1", datetime(2024, 1, 3, tzinfo=UTC)),
            art("n2", datetime(2024, 1, 2, tzinfo=UTC)),
            art("n3", datetime(2024, 1, 1, tzinfo=UTC)),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=2))
        self.assertEqual(plan["keep"], ["n1", "n2"])
        self.assertEqual(plan["prune"], ["n3"])
        self.assertEqual(plan["reasons"], {"n1": ["latest"], "n2": ["latest"]})

    def test_pinned_artifacts_are_never_pruned(self) -> None:
        items = [
            art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), 100, pinned=True),
            art("new", datetime(2024, 1, 1, tzinfo=UTC), 1),
            art("old", datetime(2021, 1, 1, tzinfo=UTC), 50),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1))
        self.assertIn("old-pinned", plan["keep"])
        self.assertNotIn("old-pinned", plan["prune"])
        self.assertEqual(plan["reasons"]["old-pinned"], ["pinned"])
        self.assertEqual(plan["prune"], ["old"])
        self.assertEqual(plan["reclaimed_bytes"], 50)

    def test_pinned_with_zero_policy_only_keeps_pins(self) -> None:
        items = [
            art("p", datetime(2024, 1, 1, tzinfo=UTC), 3, pinned=True),
            art("q", datetime(2024, 1, 2, tzinfo=UTC), 4),
        ]
        plan = plan_retention(items)
        self.assertEqual(plan["keep"], ["p"])
        self.assertEqual(plan["prune"], ["q"])
        self.assertEqual(plan["reclaimed_bytes"], 4)

    def test_reasons_accumulate_for_overlapping_buckets(self) -> None:
        items = [art("a", datetime(2024, 3, 10, 12, tzinfo=UTC))]
        plan = plan_retention(items, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1))
        self.assertEqual(plan["reasons"]["a"], ["daily", "hourly", "monthly", "weekly"])

    def test_min_latest_larger_than_artifact_count_keeps_all(self) -> None:
        items = [
            art("a", datetime(2024, 1, 1, tzinfo=UTC), 2),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), 3),
        ]
        plan = plan_retention(items, RetentionPolicy(min_latest=10))
        self.assertEqual(plan["keep"], ["b", "a"])
        self.assertEqual(plan["prune"], [])
        self.assertEqual(plan["reclaimed_bytes"], 0)

    def test_pinned_older_item_survives_when_bucket_is_taken_by_newer(self) -> None:
        items = [
            art("newer", datetime(2024, 5, 2, 10, tzinfo=UTC), 8),
            art("pinned-older", datetime(2024, 5, 2, 9, tzinfo=UTC), 6, pinned=True),
            art("plain-older", datetime(2024, 5, 2, 8, tzinfo=UTC), 4),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=1))
        self.assertEqual(plan["keep"], ["newer", "pinned-older"])
        self.assertEqual(plan["prune"], ["plain-older"])
        self.assertEqual(plan["reclaimed_bytes"], 4)
        self.assertEqual(plan["reasons"]["newer"], ["daily"])
        self.assertEqual(plan["reasons"]["pinned-older"], ["pinned"])

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], RetentionPolicy(hourly=3)),
            {"keep": [], "prune": [], "reclaimed_bytes": 0, "reasons": {}},
        )

    def test_no_pinned_or_protected_artifact_is_pruned(self) -> None:
        base = datetime(2024, 6, 1, tzinfo=UTC)
        items = [
            art(f"a{i}", base - timedelta(hours=i * 7), 1, pinned=(i % 5 == 0))
            for i in range(30)
        ]
        policy = RetentionPolicy(hourly=1, daily=2, weekly=1, monthly=1, min_latest=3)
        plan = plan_retention(items, policy)
        pinned = {item["name"] for item in items if item["pinned"]}
        newest = {"a0", "a1", "a2"}
        self.assertTrue(pinned.isdisjoint(plan["prune"]))
        self.assertTrue(newest.isdisjoint(plan["prune"]))
        self.assertEqual(plan["reclaimed_bytes"], len(plan["prune"]))
        self.assertEqual(sorted(plan["keep"] + plan["prune"]), sorted(item["name"] for item in items))

    def test_rejects_malformed_input(self) -> None:
        good = art("a", datetime(2024, 1, 1, tzinfo=UTC))
        cases = [
            ("not-seq", "abc", TypeError),
            ("not-mapping", ["x"], TypeError),
            ("blank-name", [dict(good, name="  ")], ValueError),
            ("naive", [dict(good, timestamp=datetime(2024, 1, 1))], ValueError),
            ("str-ts", [dict(good, timestamp="2024-01-01")], TypeError),
            ("neg-size", [dict(good, size_bytes=-1)], ValueError),
            ("float-size", [dict(good, size_bytes=1.5)], TypeError),
            ("bool-size", [dict(good, size_bytes=True)], TypeError),
            ("bad-pinned", [dict(good, pinned="yes")], TypeError),
            ("dupe", [good, dict(good)], ValueError),
        ]
        for label, data, exc in cases:
            with self.subTest(label):
                with self.assertRaises(exc):
                    plan_retention(data)

    def test_rejects_invalid_policy(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(TypeError):
            RetentionPolicy(weekly=1.0)
        with self.assertRaises(TypeError):
            RetentionPolicy(min_latest=True)


if __name__ == "__main__":
    unittest.main()
