import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9a_016 import RetentionPolicy, plan_retention

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)  # Friday


def art(name: str, created: datetime, size: int = 100, pinned: bool = False) -> dict:
    return {"name": name, "created_at": created, "size_bytes": size, "pinned": pinned}


class TestPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetentionPolicy()
        self.assertEqual((policy.hourly, policy.daily, policy.weekly, policy.monthly), (0, 0, 0, 0))
        self.assertEqual(policy.keep_latest, 1)

    def test_rejects_negative_and_non_integer(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(TypeError):
            RetentionPolicy(weekly=1.5)
        with self.assertRaises(TypeError):
            RetentionPolicy(monthly=True)


class TestPlanRetention(unittest.TestCase):
    def test_zero_counts_keep_only_latest_floor(self) -> None:
        arts = [
            art("n0", BASE, size=10),
            art("n1", BASE - timedelta(days=1), size=20),
            art("n2", BASE - timedelta(days=2), size=30),
        ]
        result = plan_retention(arts, RetentionPolicy())
        self.assertEqual(result["keep"], ["n0"])
        self.assertEqual(result["prune"], ["n1", "n2"])
        self.assertEqual(result["kept_bytes"], 10)
        self.assertEqual(result["reclaimed_bytes"], 50)

    def test_zero_floor_and_zero_counts_prunes_everything(self) -> None:
        arts = [art("a", BASE, size=5), art("b", BASE - timedelta(hours=1), size=7)]
        result = plan_retention(arts, RetentionPolicy(keep_latest=0))
        self.assertEqual(result["keep"], [])
        self.assertEqual(result["prune"], ["a", "b"])
        self.assertEqual(result["reclaimed_bytes"], 12)
        self.assertEqual(result["kept_bytes"], 0)

    def test_default_policy_when_none_given(self) -> None:
        arts = [art("n0", BASE), art("n1", BASE - timedelta(days=1))]
        self.assertEqual(plan_retention(arts)["keep"], ["n0"])

    def test_daily_keeps_newest_per_utc_day(self) -> None:
        arts = [
            art("n0", BASE),  # 03-15 12:00
            art("n1", BASE - timedelta(hours=1)),  # 03-15 11:00
            art("n2", BASE - timedelta(days=1)),  # 03-14 12:00
            art("n3", BASE - timedelta(days=2)),  # 03-13 12:00
            art("n4", BASE - timedelta(days=3)),  # 03-12 12:00
        ]
        result = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(result["keep"], ["n0", "n2"])
        self.assertEqual(result["prune"], ["n1", "n3", "n4"])

    def test_hourly_keeps_newest_per_utc_hour(self) -> None:
        arts = [
            art("a", datetime(2024, 3, 15, 12, 30, tzinfo=UTC)),
            art("b", datetime(2024, 3, 15, 12, 10, tzinfo=UTC)),
            art("c", datetime(2024, 3, 15, 11, 50, tzinfo=UTC)),
            art("d", datetime(2024, 3, 15, 10, 0, tzinfo=UTC)),
        ]
        result = plan_retention(arts, RetentionPolicy(hourly=2))
        self.assertEqual(result["keep"], ["a", "c"])
        self.assertEqual(result["prune"], ["b", "d"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        arts = [
            art("w0", datetime(2024, 3, 15, 12, tzinfo=UTC)),  # week of 03-11
            art("w1", datetime(2024, 3, 11, 0, 30, tzinfo=UTC)),  # same week, Monday
            art("w2", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),  # previous week, Sunday
            art("w3", datetime(2024, 3, 4, 12, tzinfo=UTC)),  # same ISO week as w2
            art("w4", datetime(2024, 2, 26, 12, tzinfo=UTC)),  # three weeks back
        ]
        result = plan_retention(arts, RetentionPolicy(weekly=2))
        self.assertEqual(result["keep"], ["w0", "w2"])
        self.assertEqual(result["prune"], ["w1", "w3", "w4"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        arts = [
            art("m0", datetime(2024, 3, 31, 23, 59, tzinfo=UTC)),
            art("m1", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
            art("m2", datetime(2024, 2, 29, 23, 0, tzinfo=UTC)),
            art("m3", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
            art("m4", datetime(2024, 1, 15, 0, 0, tzinfo=UTC)),
        ]
        result = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(result["keep"], ["m0", "m2"])
        self.assertEqual(result["prune"], ["m1", "m3", "m4"])

    def test_timezone_offsets_are_normalised_to_utc(self) -> None:
        # 23:30 on 03-15 at UTC-05:00 is 04:30 on 03-16 UTC.
        local = datetime(2024, 3, 15, 23, 30, tzinfo=timezone(timedelta(hours=-5)))
        arts = [
            art("x", local),
            art("y", datetime(2024, 3, 16, 1, 0, tzinfo=UTC)),
        ]
        result = plan_retention(arts, RetentionPolicy(daily=1, keep_latest=0))
        self.assertEqual(result["keep"], ["x"])
        self.assertEqual(result["prune"], ["y"])

    def test_pinned_artifact_survives_zero_counts(self) -> None:
        arts = [
            art("new", BASE, size=10),
            art("mid", BASE - timedelta(days=1), size=20),
            art("old", datetime(2023, 1, 1, tzinfo=UTC), size=500, pinned=True),
        ]
        result = plan_retention(arts, RetentionPolicy())
        self.assertEqual(result["keep"], ["new", "old"])
        self.assertEqual(result["prune"], ["mid"])
        self.assertEqual(result["reclaimed_bytes"], 20)
        self.assertEqual(result["kept_bytes"], 510)

    def test_pinned_with_zero_floor_still_kept(self) -> None:
        arts = [
            art("p", BASE - timedelta(days=400), pinned=True),
            art("q", BASE - timedelta(days=401)),
        ]
        result = plan_retention(arts, RetentionPolicy(keep_latest=0))
        self.assertEqual(result["keep"], ["p"])
        self.assertEqual(result["prune"], ["q"])

    def test_keep_latest_floor_protects_newest_even_outside_counts(self) -> None:
        arts = [
            art("n0", BASE, size=1),
            art("n1", BASE - timedelta(days=30), size=2),
            art("n2", BASE - timedelta(days=60), size=4),
        ]
        result = plan_retention(arts, RetentionPolicy(keep_latest=2))
        self.assertEqual(result["keep"], ["n0", "n1"])
        self.assertEqual(result["prune"], ["n2"])
        self.assertEqual(result["reclaimed_bytes"], 4)

    def test_pinned_never_appears_in_prune(self) -> None:
        arts = [art(f"p{i}", BASE - timedelta(days=i), pinned=(i % 2 == 0)) for i in range(6)]
        result = plan_retention(arts, RetentionPolicy(daily=1, keep_latest=1))
        pinned = {a["name"] for a in arts if a["pinned"]}
        self.assertTrue(pinned.isdisjoint(result["prune"]))
        self.assertTrue(pinned.issubset(result["keep"]))

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], RetentionPolicy(daily=3)),
            {"keep": [], "prune": [], "kept_bytes": 0, "reclaimed_bytes": 0},
        )

    def test_rejects_invalid_artifacts(self) -> None:
        cases = [
            ("not a sequence", TypeError),
            ([42], TypeError),
            ([{"name": "", "created_at": BASE, "size_bytes": 1}], ValueError),
            ([{"name": "a", "created_at": "2024-01-01", "size_bytes": 1}], ValueError),
            ([{"name": "a", "created_at": datetime(2024, 1, 1), "size_bytes": 1}], ValueError),
            ([{"name": "a", "created_at": BASE, "size_bytes": -1}], ValueError),
            ([{"name": "a", "created_at": BASE, "size_bytes": True}], ValueError),
            ([{"name": "a", "created_at": BASE, "size_bytes": 1, "pinned": "yes"}], ValueError),
            ([art("dup", BASE), art("dup", BASE)], ValueError),
        ]
        for value, error in cases:
            with self.subTest(value=value):
                with self.assertRaises(error):
                    plan_retention(value, RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
