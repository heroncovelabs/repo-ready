import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_004 import plan_retention

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 10, pinned: object = None) -> dict:
    record = {"name": name, "created_at": when, "size_bytes": size}
    if pinned is not None:
        record["pinned"] = pinned
    return record


BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


class TestClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("a", BASE),
            art("b", BASE - timedelta(minutes=10)),
            art("c", BASE - timedelta(hours=1)),
            art("d", BASE - timedelta(hours=2)),
        ]
        result = plan_retention(arts, hourly=2)
        self.assertEqual(result["keep"], ["a", "b"])
        self.assertEqual(result["prune"], ["c", "d"])

    def test_daily_keeps_newest_per_utc_day(self) -> None:
        arts = [
            art("d0", datetime(2024, 3, 15, 23, 59, tzinfo=UTC)),
            art("d1", datetime(2024, 3, 15, 0, 0, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 14, 10, 0, tzinfo=UTC)),
            art("d3", datetime(2024, 3, 13, 10, 0, tzinfo=UTC)),
        ]
        result = plan_retention(arts, daily=2)
        self.assertEqual(result["keep"], ["d0", "d2"])
        self.assertEqual(result["prune"], ["d1", "d3"])

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        # 2024-03-10 is a Sunday (ISO week 10); 2024-03-11 is Monday (week 11).
        arts = [
            art("mon11", datetime(2024, 3, 11, 0, 0, tzinfo=UTC)),
            art("sun10", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
            art("mon18", datetime(2024, 3, 18, 1, 0, tzinfo=UTC)),
        ]
        result = plan_retention(arts, weekly=2)
        self.assertEqual(result["keep"], ["mon18", "mon11"])
        self.assertEqual(result["prune"], ["sun10"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        arts = [
            art("mar", datetime(2024, 3, 1, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 28, 23, 0, tzinfo=UTC)),
            art("feb-early", datetime(2024, 2, 1, tzinfo=UTC)),
            art("jan", datetime(2024, 1, 31, tzinfo=UTC)),
        ]
        result = plan_retention(arts, monthly=2)
        self.assertEqual(result["keep"], ["mar", "feb"])
        self.assertEqual(result["prune"], ["feb-early", "jan"])

    def test_year_boundary_is_distinct_month(self) -> None:
        arts = [
            art("jan24", datetime(2024, 1, 2, tzinfo=UTC)),
            art("dec23", datetime(2023, 12, 30, tzinfo=UTC)),
        ]
        result = plan_retention(arts, monthly=2, min_latest=0)
        self.assertEqual(result["keep"], ["jan24", "dec23"])

    def test_zero_counts_prune_everything_beyond_floor(self) -> None:
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        result = plan_retention(arts)
        self.assertEqual(result["keep"], ["a"])
        self.assertEqual(result["prune"], ["b"])
        self.assertEqual(result["protected"], ["a"])

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([]),
            {"keep": [], "prune": [], "protected": [], "reclaimed_bytes": 0},
        )

    def test_name_whitespace_is_stripped(self) -> None:
        result = plan_retention([art("  a ", BASE)])
        self.assertEqual(result["keep"], ["a"])

    def test_timezone_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 01:30 at +02:00 is 23:30 UTC on the previous day.
        local = datetime(2024, 3, 16, 1, 30, tzinfo=plus_two)
        arts = [
            art("late", datetime(2024, 3, 15, 23, 45, tzinfo=UTC)),
            art("local", local),
        ]
        result = plan_retention(arts, daily=2, min_latest=0)
        self.assertEqual(result["keep"], ["late"])
        self.assertEqual(result["prune"], ["local"])


class TestProtection(unittest.TestCase):
    def test_pinned_artifact_survives_zero_counts(self) -> None:
        arts = [
            art("new", BASE),
            art("old", BASE - timedelta(days=30), size=50, pinned=True),
            art("older", BASE - timedelta(days=60), size=70),
        ]
        result = plan_retention(arts, min_latest=1)
        self.assertEqual(result["keep"], ["new", "old"])
        self.assertEqual(result["prune"], ["older"])
        self.assertEqual(result["protected"], ["new", "old"])
        self.assertEqual(result["reclaimed_bytes"], 70)

    def test_pinned_false_is_not_protected(self) -> None:
        arts = [art("new", BASE), art("old", BASE - timedelta(days=1), pinned=False)]
        result = plan_retention(arts)
        self.assertEqual(result["prune"], ["old"])

    def test_min_latest_floor_keeps_n_newest_with_zero_counts(self) -> None:
        arts = [art(f"a{i}", BASE - timedelta(days=i), size=5) for i in range(5)]
        result = plan_retention(arts, min_latest=3)
        self.assertEqual(result["keep"], ["a0", "a1", "a2"])
        self.assertEqual(result["protected"], ["a0", "a1", "a2"])
        self.assertEqual(result["prune"], ["a3", "a4"])
        self.assertEqual(result["reclaimed_bytes"], 10)

    def test_min_latest_zero_allows_pruning_everything(self) -> None:
        arts = [art("a", BASE, size=3), art("b", BASE - timedelta(days=1), size=4)]
        result = plan_retention(arts, min_latest=0)
        self.assertEqual(result["keep"], [])
        self.assertEqual(result["prune"], ["a", "b"])
        self.assertEqual(result["protected"], [])
        self.assertEqual(result["reclaimed_bytes"], 7)

    def test_min_latest_larger_than_input_keeps_all(self) -> None:
        arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
        result = plan_retention(arts, min_latest=10)
        self.assertEqual(result["keep"], ["a", "b"])
        self.assertEqual(result["prune"], [])
        self.assertEqual(result["reclaimed_bytes"], 0)

    def test_pinned_and_gfs_overlap_counted_once(self) -> None:
        arts = [art("a", BASE, pinned=True), art("b", BASE - timedelta(minutes=5))]
        result = plan_retention(arts, hourly=1, min_latest=0)
        self.assertEqual(result["keep"], ["a"])
        self.assertEqual(result["prune"], ["b"])
        self.assertEqual(result["protected"], ["a"])

    def test_pinned_is_never_pruned_under_any_policy(self) -> None:
        arts = [art(f"p{i}", BASE - timedelta(days=i), size=1, pinned=True) for i in range(6)]
        arts.append(art("loose", BASE - timedelta(days=9), size=100))
        result = plan_retention(arts, min_latest=0)
        self.assertEqual(result["prune"], ["loose"])
        self.assertEqual(result["reclaimed_bytes"], 100)
        for name in (f"p{i}" for i in range(6)):
            self.assertIn(name, result["keep"])
            self.assertNotIn(name, result["prune"])


class TestNoProtectedPruned(unittest.TestCase):
    def test_protected_names_never_appear_in_prune(self) -> None:
        arts = [
            art("n0", BASE, size=1),
            art("n1", BASE - timedelta(hours=1), size=2, pinned=True),
            art("n2", BASE - timedelta(days=1), size=4),
            art("n3", BASE - timedelta(days=40), size=8, pinned=True),
            art("n4", BASE - timedelta(days=400), size=16),
        ]
        result = plan_retention(arts, daily=1, min_latest=2)
        self.assertEqual(set(result["protected"]) & set(result["prune"]), set())
        self.assertEqual(result["protected"], ["n0", "n1", "n3"])
        self.assertEqual(result["prune"], ["n2", "n4"])
        self.assertEqual(result["reclaimed_bytes"], 20)


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes_only(self) -> None:
        arts = [
            art("keep", BASE, size=1000),
            art("gone1", BASE - timedelta(days=1), size=250),
            art("gone2", BASE - timedelta(days=2), size=750),
        ]
        result = plan_retention(arts, min_latest=1)
        self.assertEqual(result["reclaimed_bytes"], 1000)
        self.assertEqual(result["prune"], ["gone1", "gone2"])

    def test_size_defaults_are_exact_for_zero_sized_artifacts(self) -> None:
        arts = [art("a", BASE, size=0), art("b", BASE - timedelta(days=1), size=0)]
        result = plan_retention(arts, min_latest=1)
        self.assertEqual(result["prune"], ["b"])
        self.assertEqual(result["reclaimed_bytes"], 0)


class TestValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))])

    def test_rejects_non_datetime_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([{"name": "a", "created_at": "2024-01-01", "size_bytes": 1}])

    def test_rejects_missing_field(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([{"name": "a", "created_at": BASE}])

    def test_rejects_blank_name(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("  ", BASE)])

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE - timedelta(days=1))])

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, size=-1)])

    def test_rejects_non_int_size(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, size=1.5)])

    def test_rejects_non_bool_pinned(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, pinned="yes")])

    def test_rejects_negative_counts(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    plan_retention([], **{label: -1})

    def test_rejects_non_int_counts(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([], daily=1.0)
        with self.assertRaises(TypeError):
            plan_retention([], weekly=True)

    def test_rejects_non_sequence_artifacts(self) -> None:
        for value in (None, "abc", {"name": "a"}, 3):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    plan_retention(value)

    def test_rejects_non_mapping_item(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["not-a-mapping"])


if __name__ == "__main__":
    unittest.main()
