import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_064 import plan_retention


def art(name, when, size=10, pinned=False):
    return {
        "name": name,
        "created_at": datetime.fromisoformat(when),
        "size_bytes": size,
        "pinned": pinned,
    }


class TestHourlyDailyBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", "2024-03-15T10:05:00+00:00", size=100),
            art("b", "2024-03-15T10:50:00+00:00", size=200),
            art("c", "2024-03-15T09:30:00+00:00", size=300),
            art("d", "2024-03-15T08:00:00+00:00", size=400),
        ]
        plan = plan_retention(artifacts, hourly=2, latest=0)
        self.assertEqual(plan["keep"], ["b", "c"])
        self.assertEqual(plan["prune"], ["a", "d"])
        self.assertEqual(plan["reclaimed_bytes"], 500)
        self.assertEqual(plan["kept_bytes"], 500)
        self.assertEqual(plan["protected"], [])

    def test_daily_keeps_newest_per_utc_day(self) -> None:
        artifacts = [
            art("x", "2024-03-15T10:00:00+00:00"),
            art("y", "2024-03-15T09:00:00+00:00"),
            art("z", "2024-03-14T23:00:00+00:00"),
            art("w", "2024-03-13T12:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, daily=2, latest=0)
        self.assertEqual(plan["keep"], ["x", "z"])
        self.assertEqual(plan["prune"], ["y", "w"])

    def test_day_boundary_uses_utc_midnight(self) -> None:
        artifacts = [
            art("late", "2024-03-14T23:59:59+00:00"),
            art("early", "2024-03-14T00:00:00+00:00"),
            art("next", "2024-03-15T00:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, daily=2, latest=0)
        self.assertEqual(plan["keep"], ["next", "late"])
        self.assertEqual(plan["prune"], ["early"])


class TestWeeklyMonthlyBuckets(unittest.TestCase):
    def test_weekly_uses_iso_weeks(self) -> None:
        # 2024-03-11 (Mon) to 2024-03-17 (Sun) is ISO week 11; 2024-03-04 is week 10.
        artifacts = [
            art("p", "2024-03-17T00:00:00+00:00"),
            art("q", "2024-03-11T08:00:00+00:00"),
            art("r", "2024-03-04T12:00:00+00:00"),
            art("s", "2024-02-26T12:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, weekly=2, latest=0)
        self.assertEqual(plan["keep"], ["p", "r"])
        self.assertEqual(plan["prune"], ["q", "s"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        artifacts = [
            art("a", "2024-03-31T23:59:00+00:00"),
            art("b", "2024-03-01T00:00:00+00:00"),
            art("c", "2024-02-29T12:00:00+00:00"),
            art("d", "2023-12-31T12:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, monthly=2, latest=0)
        self.assertEqual(plan["keep"], ["a", "c"])
        self.assertEqual(plan["prune"], ["b", "d"])

    def test_bucket_counts_combine(self) -> None:
        artifacts = [
            art("new", "2024-03-15T12:00:00+00:00"),
            art("same_day", "2024-03-15T01:00:00+00:00"),
            art("last_month", "2024-02-10T12:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, daily=1, monthly=2, latest=0)
        self.assertEqual(plan["keep"], ["new", "last_month"])
        self.assertEqual(plan["prune"], ["same_day"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc(self) -> None:
        # 09:00+05:00 is 04:00Z on the same UTC day as 03:30Z.
        artifacts = [
            art("local", "2024-03-15T09:00:00+05:00"),
            art("utc", "2024-03-15T03:30:00+00:00"),
        ]
        plan = plan_retention(artifacts, daily=1, latest=0)
        self.assertEqual(plan["keep"], ["local"])
        self.assertEqual(plan["prune"], ["utc"])

    def test_utc_day_differs_from_local_day(self) -> None:
        # 2024-03-14T23:30-02:00 is 2024-03-15T01:30Z, the same UTC day as
        # 2024-03-15T00:30Z even though the local dates differ.
        artifacts = [
            art("evening", "2024-03-14T23:30:00-02:00"),
            art("morning", "2024-03-15T00:30:00+00:00"),
        ]
        plan = plan_retention(artifacts, daily=2, latest=0)
        self.assertEqual(plan["keep"], ["evening"])
        self.assertEqual(plan["prune"], ["morning"])

    def test_timezone_aware_timedelta_offsets(self) -> None:
        base = datetime(2024, 3, 15, 12, 0, tzinfo=timezone(timedelta(hours=-3)))
        artifacts = [
            {"name": "a", "created_at": base, "size_bytes": 1},
            {"name": "b", "created_at": base - timedelta(hours=1), "size_bytes": 2},
        ]
        plan = plan_retention(artifacts, hourly=1, latest=0)
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["prune"], ["b"])
        self.assertEqual(plan["reclaimed_bytes"], 2)

    def test_naive_datetime_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", "2024-03-15T10:00:00")])


class TestPinsAndSafetyFloor(unittest.TestCase):
    def test_pinned_artifact_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("old_pin", "2020-01-01T00:00:00+00:00", size=50, pinned=True),
            art("old", "2020-01-02T00:00:00+00:00", size=70),
        ]
        plan = plan_retention(artifacts, latest=0)
        self.assertEqual(plan["keep"], ["old_pin"])
        self.assertEqual(plan["prune"], ["old"])
        self.assertEqual(plan["protected"], ["old_pin"])
        self.assertEqual(plan["reclaimed_bytes"], 70)

    def test_latest_floor_kept_with_zero_counts(self) -> None:
        artifacts = [
            art("n1", "2024-03-15T10:00:00+00:00"),
            art("n2", "2024-03-14T10:00:00+00:00"),
            art("n3", "2024-03-13T10:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, latest=2)
        self.assertEqual(plan["keep"], ["n1", "n2"])
        self.assertEqual(plan["prune"], ["n3"])
        self.assertEqual(plan["protected"], ["n1", "n2"])

    def test_default_latest_keeps_newest_only(self) -> None:
        artifacts = [
            art("n1", "2024-03-15T10:00:00+00:00"),
            art("n2", "2024-03-14T10:00:00+00:00"),
        ]
        plan = plan_retention(artifacts)
        self.assertEqual(plan["keep"], ["n1"])
        self.assertEqual(plan["prune"], ["n2"])

    def test_latest_larger_than_input_keeps_all(self) -> None:
        artifacts = [art("a", "2024-03-15T10:00:00+00:00")]
        plan = plan_retention(artifacts, latest=5)
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["prune"], [])

    def test_pinned_never_pruned_even_with_full_policy(self) -> None:
        artifacts = [
            art("pin", "2019-06-01T00:00:00+00:00", pinned=True),
            art("a", "2024-03-15T10:00:00+00:00"),
            art("b", "2024-03-15T09:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, hourly=5, daily=5, weekly=5, monthly=5, latest=0)
        self.assertIn("pin", plan["keep"])
        self.assertNotIn("pin", plan["prune"])
        self.assertEqual(sorted(plan["keep"] + plan["prune"]), ["a", "b", "pin"])


class TestProtectionInvariant(unittest.TestCase):
    def test_protected_artifacts_never_pruned(self) -> None:
        artifacts = [
            art("pin_old", "2019-06-01T00:00:00+00:00", pinned=True),
            art("floor_old", "2019-05-01T00:00:00+00:00"),
            art("new", "2024-03-15T10:00:00+00:00"),
            art("mid", "2024-02-15T10:00:00+00:00"),
            art("plain_old", "2018-01-01T00:00:00+00:00"),
        ]
        plan = plan_retention(artifacts, latest=2)
        # The two newest (new, mid) are the safety floor; pin_old is pinned.
        self.assertEqual(plan["protected"], ["new", "mid", "pin_old"])
        self.assertEqual(plan["prune"], ["floor_old", "plain_old"])
        self.assertFalse(set(plan["protected"]) & set(plan["prune"]))
        self.assertEqual(plan["reclaimed_bytes"], 20)


class TestByteReclamation(unittest.TestCase):
    def test_reclaimed_and_kept_bytes_sum_to_total(self) -> None:
        artifacts = [
            art("a", "2024-03-15T10:00:00+00:00", size=1000),
            art("b", "2024-03-14T10:00:00+00:00", size=250),
            art("c", "2024-03-13T10:00:00+00:00", size=75, pinned=True),
        ]
        plan = plan_retention(artifacts, daily=1, latest=0)
        self.assertEqual(plan["prune"], ["b"])
        self.assertEqual(plan["reclaimed_bytes"], 250)
        self.assertEqual(plan["kept_bytes"], 1075)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("a", "2024-03-15T10:00:00+00:00", size=5)]
        plan = plan_retention(artifacts, daily=1)
        self.assertEqual(plan["reclaimed_bytes"], 0)
        self.assertEqual(plan["prune"], [])

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([]),
            {
                "keep": [],
                "prune": [],
                "protected": [],
                "reclaimed_bytes": 0,
                "kept_bytes": 0,
            },
        )


class TestValidation(unittest.TestCase):
    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([], daily=-1)
        with self.assertRaises(ValueError):
            plan_retention([], latest=-1)

    def test_non_integer_count_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([], weekly=1.5)
        with self.assertRaises(TypeError):
            plan_retention([], monthly=True)

    def test_non_sequence_rejected(self) -> None:
        for value in (None, "abc", {"name": "a"}):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    plan_retention(value)

    def test_artifact_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["a"])

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("  ", "2024-03-15T10:00:00+00:00")])

    def test_duplicate_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(
                [
                    art("a", "2024-03-15T10:00:00+00:00"),
                    art("a", "2024-03-14T10:00:00+00:00"),
                ]
            )

    def test_created_at_must_be_datetime(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([{"name": "a", "created_at": "2024-03-15", "size_bytes": 1}])

    def test_size_must_be_non_negative_integer(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", "2024-03-15T10:00:00+00:00", size=-1)])
        with self.assertRaises(TypeError):
            plan_retention([art("a", "2024-03-15T10:00:00+00:00", size=1.0)])

    def test_pinned_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", "2024-03-15T10:00:00+00:00", pinned="yes")])


if __name__ == "__main__":
    unittest.main()
