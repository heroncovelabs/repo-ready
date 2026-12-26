import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o6a_179 import RetentionPolicy, plan_retention

UTC = timezone.utc


def artifact(name: str, when: datetime, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


A = artifact("a", datetime(2024, 1, 31, 12, 0, tzinfo=UTC), 10)
B = artifact("b", datetime(2024, 1, 31, 11, 0, tzinfo=UTC), 20)
C = artifact("c", datetime(2024, 1, 30, 10, 0, tzinfo=UTC), 30)
D = artifact("d", datetime(2024, 1, 15, 9, 0, tzinfo=UTC), 40)
E = artifact("e", datetime(2023, 12, 31, 23, 0, tzinfo=UTC), 50)
SAMPLE = [C, E, A, D, B]


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan["keep"], ["a", "b"])
        self.assertEqual(plan["prune"], ["c", "d", "e"])
        self.assertEqual(plan["reasons"], {"a": ["hourly"], "b": ["hourly"]})

    def test_daily_keeps_newest_per_utc_day(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(plan["keep"], ["a", "c"])
        self.assertEqual(plan["prune"], ["b", "d", "e"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan["keep"], ["a", "e"])
        self.assertEqual(plan["prune"], ["b", "c", "d"])

    def test_weekly_uses_monday_start(self) -> None:
        sunday = artifact("sun", datetime(2024, 1, 7, 10, 0, tzinfo=UTC), 5)
        monday = artifact("mon", datetime(2024, 1, 8, 10, 0, tzinfo=UTC), 7)
        one_week = plan_retention([sunday, monday], RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(one_week["keep"], ["mon"])
        self.assertEqual(one_week["reclaimed_bytes"], 5)
        two_weeks = plan_retention([sunday, monday], RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(two_weeks["keep"], ["mon", "sun"])
        self.assertEqual(two_weeks["prune"], [])

    def test_hour_boundary_uses_utc_hour(self) -> None:
        early = artifact("early", datetime(2024, 3, 1, 0, 59, 59, tzinfo=UTC))
        late = artifact("late", datetime(2024, 3, 1, 1, 0, 0, tzinfo=UTC))
        plan = plan_retention([early, late], RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan["keep"], ["late", "early"])

    def test_non_utc_offset_is_converted_before_bucketing(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 2024-01-31 20:00 at UTC-5 is 2024-02-01 01:00 UTC, so it is a February artifact.
        shifted = artifact("shifted", datetime(2024, 1, 31, 20, 0, tzinfo=minus_five))
        january = artifact("jan", datetime(2024, 1, 31, 12, 0, tzinfo=UTC))
        plan = plan_retention([january, shifted], RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(plan["keep"], ["shifted", "jan"])
        daily = plan_retention([january, shifted], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(daily["keep"], ["shifted", "jan"])


class TestSafetyAndPins(unittest.TestCase):
    def test_zero_policy_keeps_only_latest_floor(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy())
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["reasons"], {"a": ["latest"]})
        self.assertEqual(plan["prune"], ["b", "c", "d", "e"])

    def test_min_latest_floor_survives_zero_counts(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(min_latest=3))
        self.assertEqual(plan["keep"], ["a", "b", "c"])
        self.assertEqual(plan["reasons"]["c"], ["latest"])
        self.assertEqual(plan["prune"], ["d", "e"])

    def test_pinned_artifact_kept_with_zero_counts(self) -> None:
        pinned_old = artifact("old", datetime(2020, 1, 1, tzinfo=UTC), 99, pinned=True)
        plan = plan_retention([A, pinned_old], RetentionPolicy(min_latest=0))
        self.assertEqual(plan["keep"], ["old"])
        self.assertEqual(plan["prune"], ["a"])
        self.assertEqual(plan["reasons"], {"old": ["pinned"]})
        self.assertEqual(plan["reclaimed_bytes"], 10)

    def test_pinned_and_bucket_reasons_are_combined(self) -> None:
        pinned_b = artifact("b", datetime(2024, 1, 31, 11, 0, tzinfo=UTC), 20, pinned=True)
        plan = plan_retention([A, pinned_b], RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(plan["keep"], ["a", "b"])
        self.assertEqual(plan["reasons"]["b"], ["pinned", "hourly"])

    def test_pinned_is_never_pruned_even_when_all_zero(self) -> None:
        pinned = [artifact(f"p{i}", datetime(2024, 1, i + 1, tzinfo=UTC), 1, True) for i in range(4)]
        plan = plan_retention(pinned, RetentionPolicy(min_latest=0))
        self.assertEqual(plan["prune"], [])
        self.assertEqual(sorted(plan["keep"]), ["p0", "p1", "p2", "p3"])

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=5, daily=5))
        self.assertEqual(plan, {"keep": [], "prune": [], "reclaimed_bytes": 0, "reasons": {}})

    def test_default_policy_keeps_newest(self) -> None:
        plan = plan_retention(SAMPLE)
        self.assertEqual(plan["keep"], ["a"])


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(hourly=1, min_latest=1))
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["reclaimed_bytes"], 20 + 30 + 40 + 50)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(hourly=5, daily=5, weekly=5, monthly=5, min_latest=5))
        self.assertEqual(plan["prune"], [])
        self.assertEqual(plan["reclaimed_bytes"], 0)

    def test_keep_and_prune_partition_inputs(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(daily=1, weekly=1, monthly=1, min_latest=2))
        self.assertEqual(sorted(plan["keep"] + plan["prune"]), ["a", "b", "c", "d", "e"])
        self.assertFalse(set(plan["keep"]) & set(plan["prune"]))

    def test_pinned_and_latest_never_marked_for_deletion(self) -> None:
        pinned_d = artifact("d", datetime(2024, 1, 15, 9, 0, tzinfo=UTC), 40, pinned=True)
        items = [C, E, A, pinned_d, B]
        policies = [
            RetentionPolicy(),
            RetentionPolicy(min_latest=2),
            RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=0),
            RetentionPolicy(hourly=9, daily=9, weekly=9, monthly=9, min_latest=3),
        ]
        for policy in policies:
            with self.subTest(policy=policy):
                plan = plan_retention(items, policy)
                self.assertNotIn("d", plan["prune"])
                latest = [item["name"] for item in sorted(items, key=lambda i: i["created_at"], reverse=True)]
                for name in latest[: policy.min_latest]:
                    self.assertNotIn(name, plan["prune"])
                self.assertEqual(plan["reclaimed_bytes"], sum(
                    item["size_bytes"] for item in items if item["name"] in plan["prune"]
                ))

    def test_pinned_bytes_are_not_reclaimed(self) -> None:
        pinned_e = artifact("e", datetime(2023, 12, 31, 23, 0, tzinfo=UTC), 50, pinned=True)
        plan = plan_retention([A, B, C, D, pinned_e], RetentionPolicy(min_latest=1))
        self.assertNotIn("e", plan["prune"])
        self.assertEqual(plan["reclaimed_bytes"], 20 + 30 + 40)


class TestValidation(unittest.TestCase):
    def test_naive_timestamp_rejected(self) -> None:
        naive = artifact("n", datetime(2024, 1, 1))
        with self.assertRaises(ValueError):
            plan_retention([naive])

    def test_non_datetime_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([artifact("s", "2024-01-01T00:00:00Z")])

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([artifact("x", datetime(2024, 1, 1, tzinfo=UTC), -1)])

    def test_bool_size_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([artifact("x", datetime(2024, 1, 1, tzinfo=UTC), True)])

    def test_blank_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([artifact("  ", datetime(2024, 1, 1, tzinfo=UTC))])

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([A, dict(A)])

    def test_non_mapping_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["build-1"])

    def test_non_bool_pinned_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([artifact("x", datetime(2024, 1, 1, tzinfo=UTC), 1, pinned="yes")])

    def test_string_artifacts_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("abc")

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_non_int_count_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RetentionPolicy(weekly=1.5)
        with self.assertRaises(TypeError):
            RetentionPolicy(monthly=True)

    def test_wrong_policy_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([A], {"daily": 1})


if __name__ == "__main__":
    unittest.main()
