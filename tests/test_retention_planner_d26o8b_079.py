import itertools
import json
import unittest
from datetime import date, datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8b_079 import (
    BuildArtifact,
    KeptArtifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

NO_RULES = RetentionPolicy(min_latest=0)


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)


def artifact(
    artifact_id: str, created_at: datetime, size: int = 1, *, pinned: bool = False
) -> BuildArtifact:
    return BuildArtifact(artifact_id, created_at, size, pinned)


def kept_ids(plan: RetentionPlan) -> list[str]:
    return [kept.artifact.artifact_id for kept in plan.keep]


def pruned_ids(plan: RetentionPlan) -> list[str]:
    return [item.artifact_id for item in plan.prune]


def reasons(plan: RetentionPlan) -> dict[str, tuple[str, ...]]:
    return {kept.artifact.artifact_id: kept.reasons for kept in plan.keep}


class TestBuildArtifact(unittest.TestCase):
    def test_normalizes_aware_timestamp_to_utc(self) -> None:
        local = datetime(2024, 3, 1, 1, 30, tzinfo=timezone(timedelta(hours=2)))
        item = artifact("a", local)
        self.assertEqual(item.created_at, utc(2024, 2, 29, 23, 30))
        self.assertIs(item.created_at.tzinfo, timezone.utc)

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaisesRegex(RetentionError, "timezone-aware"):
            artifact("a", datetime(2024, 1, 1))

    def test_rejects_non_datetime_timestamp(self) -> None:
        for value in (None, "2024-01-01T00:00:00Z", 0, date(2024, 1, 1)):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RetentionError, "must be a datetime"):
                    artifact("a", value)

    def test_rejects_timestamp_that_overflows_in_utc(self) -> None:
        east = timezone(timedelta(hours=1))
        with self.assertRaisesRegex(RetentionError, "out of range"):
            artifact("a", datetime.min.replace(tzinfo=east))

    def test_rejects_invalid_id(self) -> None:
        for value in ("", "  ", None, 7):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RetentionError, "artifact_id"):
                    artifact(value, utc(2024, 1, 1))

    def test_rejects_invalid_size(self) -> None:
        for value in (-1, 1.5, True, "1", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RetentionError, "size_bytes"):
                    artifact("a", utc(2024, 1, 1), value)

    def test_rejects_non_boolean_pin(self) -> None:
        for value in (1, "yes", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RetentionError, "pinned"):
                    artifact("a", utc(2024, 1, 1), pinned=value)


class TestRetentionPolicy(unittest.TestCase):
    def test_default_policy_keeps_only_the_newest(self) -> None:
        items = [artifact("old", utc(2024, 1, 1)), artifact("new", utc(2024, 1, 2))]
        plan = plan_retention(items, RetentionPolicy())
        self.assertEqual(reasons(plan), {"new": ("latest",)})
        self.assertEqual(pruned_ids(plan), ["old"])

    def test_rejects_invalid_counts(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            for value in (-1, 1.0, True, "1", None):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(RetentionError, f"policy {name} "):
                        RetentionPolicy(**{name: value})


class TestBuckets(unittest.TestCase):
    def assert_boundary(
        self, period: str, before: datetime, boundary: datetime, inside: datetime
    ) -> None:
        """``boundary`` and ``inside`` share a bucket that ``before`` is not in."""
        items = [
            artifact("before", before),
            artifact("boundary", boundary),
            artifact("inside", inside),
        ]
        one = plan_retention(items, RetentionPolicy(**{period: 1}, min_latest=0))
        self.assertEqual(reasons(one), {"inside": (period,)})
        self.assertEqual(pruned_ids(one), ["boundary", "before"])
        two = plan_retention(items, RetentionPolicy(**{period: 2}, min_latest=0))
        self.assertEqual(reasons(two), {"inside": (period,), "before": (period,)})
        self.assertEqual(pruned_ids(two), ["boundary"])

    def test_hour_boundary(self) -> None:
        self.assert_boundary(
            "hourly",
            utc(2024, 5, 1, 9, 59, 59, 999999),
            utc(2024, 5, 1, 10),
            utc(2024, 5, 1, 10, 59, 59, 999999),
        )

    def test_day_boundary(self) -> None:
        self.assert_boundary(
            "daily",
            utc(2024, 2, 28, 23, 59, 59, 999999),
            utc(2024, 2, 29),
            utc(2024, 2, 29, 23, 59, 59, 999999),
        )

    def test_week_boundary_is_monday(self) -> None:
        self.assert_boundary(
            "weekly",
            utc(2024, 5, 5, 23, 59, 59, 999999),
            utc(2024, 5, 6),
            utc(2024, 5, 12, 23, 59, 59, 999999),
        )

    def test_iso_week_spans_new_year(self) -> None:
        # 2024-12-30 (Monday) and 2025-01-05 (Sunday) are both in 2025-W01.
        self.assert_boundary(
            "weekly", utc(2024, 12, 29, 23), utc(2024, 12, 30), utc(2025, 1, 5, 23)
        )

    def test_month_boundary(self) -> None:
        self.assert_boundary(
            "monthly",
            utc(2023, 12, 31, 23, 59, 59, 999999),
            utc(2024, 1, 1),
            utc(2024, 1, 31, 23, 59, 59, 999999),
        )

    def test_same_period_number_in_other_parent_is_a_distinct_bucket(self) -> None:
        cases = {
            "hourly": (utc(2024, 1, 1, 5), utc(2024, 1, 2, 5)),
            "daily": (utc(2024, 1, 5), utc(2024, 2, 5)),
            "weekly": (utc(2023, 1, 4), utc(2024, 1, 4)),
            "monthly": (utc(2023, 1, 5), utc(2024, 1, 5)),
        }
        for period, (older, newer) in cases.items():
            with self.subTest(period=period):
                plan = plan_retention(
                    [artifact("older", older), artifact("newer", newer)],
                    RetentionPolicy(**{period: 2}, min_latest=0),
                )
                self.assertEqual(kept_ids(plan), ["newer", "older"])

    def test_buckets_use_utc_not_local_date(self) -> None:
        east = timezone(timedelta(hours=5, minutes=30))
        west = timezone(timedelta(hours=-8))
        # Local dates are 2 May and 1 May, but both are on 1 May in UTC.
        items = [
            artifact("east", datetime(2024, 5, 2, 1, tzinfo=east)),
            artifact("west", datetime(2024, 5, 1, 15, tzinfo=west)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=5, min_latest=0))
        self.assertEqual(kept_ids(plan), ["west"])
        self.assertEqual(pruned_ids(plan), ["east"])

    def test_empty_periods_do_not_use_up_the_count(self) -> None:
        items = [
            artifact("jan", utc(2024, 1, 1)),
            artifact("mar", utc(2024, 3, 1)),
            artifact("sep", utc(2024, 9, 1)),
        ]
        plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(kept_ids(plan), ["sep", "mar"])


class TestPlanRetention(unittest.TestCase):
    def test_combined_gfs_policy(self) -> None:
        items = [
            artifact("h12", utc(2024, 5, 15, 12), 1),
            artifact("h11", utc(2024, 5, 15, 11), 2),
            artifact("h10", utc(2024, 5, 15, 10), 4),
            artifact("d14", utc(2024, 5, 14, 12), 8),
            artifact("d13", utc(2024, 5, 13, 12), 16),
            artifact("w19", utc(2024, 5, 10, 12), 32),
            artifact("w18", utc(2024, 5, 3, 12), 64),
            artifact("apr", utc(2024, 4, 20, 12), 128),
            artifact("mar", utc(2024, 3, 20, 12), 256),
        ]
        policy = RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, min_latest=1)
        plan = plan_retention(items, policy)
        self.assertEqual(
            reasons(plan),
            {
                "h12": ("latest", "hourly", "daily", "weekly", "monthly"),
                "h11": ("hourly",),
                "d14": ("daily",),
                "w19": ("weekly",),
                "apr": ("monthly",),
            },
        )
        self.assertEqual(pruned_ids(plan), ["h10", "d13", "w18", "mar"])
        self.assertEqual(plan.reclaimed_bytes, 4 + 16 + 64 + 256)
        self.assertEqual(plan.retained_bytes, 1 + 2 + 8 + 32 + 128)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3))
        self.assertEqual((plan.keep, plan.prune), ((), ()))
        self.assertEqual((plan.reclaimed_bytes, plan.retained_bytes), (0, 0))

    def test_counts_larger_than_history_keep_every_bucket(self) -> None:
        items = [artifact(f"d{day}", utc(2024, 1, day)) for day in range(1, 4)]
        plan = plan_retention(items, RetentionPolicy(daily=10**9))
        self.assertEqual(kept_ids(plan), ["d3", "d2", "d1"])
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_pins_survive_all_zero_policy(self) -> None:
        items = [
            artifact("release", utc(2001, 1, 1), 100, pinned=True),
            artifact("mid", utc(2024, 1, 1), 10),
            artifact("new", utc(2024, 1, 2), 1),
        ]
        plan = plan_retention(items, NO_RULES)
        self.assertEqual(reasons(plan), {"release": ("pinned",)})
        self.assertEqual(plan.reclaimed_bytes, 11)

    def test_latest_floor_survives_zero_counts(self) -> None:
        items = [artifact(f"m{minute}", utc(2024, 1, 1, 0, minute)) for minute in range(5)]
        plan = plan_retention(items, RetentionPolicy(min_latest=3))
        self.assertEqual(
            reasons(plan), {name: ("latest",) for name in ("m4", "m3", "m2")}
        )
        self.assertEqual(pruned_ids(plan), ["m1", "m0"])

    def test_floor_larger_than_history_keeps_everything(self) -> None:
        plan = plan_retention([artifact("a", utc(2024, 1, 1))], RetentionPolicy(min_latest=9))
        self.assertEqual(kept_ids(plan), ["a"])

    def test_pinning_never_prunes_another_artifact(self) -> None:
        times = [utc(2024, 1, 1, hour, minute) for hour in range(3) for minute in (0, 30)]
        policy = RetentionPolicy(hourly=2, min_latest=1)

        def kept_with_pin(pin: int | None) -> set[str]:
            items = [
                artifact(f"a{i}", moment, pinned=i == pin) for i, moment in enumerate(times)
            ]
            return set(kept_ids(plan_retention(items, policy)))

        baseline = kept_with_pin(None)
        for pin in range(len(times)):
            with self.subTest(pin=pin):
                self.assertEqual(kept_with_pin(pin), baseline | {f"a{pin}"})

    def test_pinned_artifact_lists_every_reason(self) -> None:
        plan = plan_retention(
            [artifact("a", utc(2024, 1, 1), pinned=True)], RetentionPolicy(daily=1)
        )
        self.assertEqual(reasons(plan), {"a": ("pinned", "latest", "daily")})

    def test_equal_timestamps_rank_by_id(self) -> None:
        items = [artifact(name, utc(2024, 1, 1)) for name in ("b", "c", "a")]
        plan = plan_retention(items, RetentionPolicy(hourly=1))
        self.assertEqual(kept_ids(plan), ["a"])
        self.assertEqual(pruned_ids(plan), ["b", "c"])

    def test_result_is_independent_of_input_order(self) -> None:
        items = [
            artifact("a", utc(2024, 1, 1)),
            artifact("b", utc(2024, 1, 1)),
            artifact("c", utc(2024, 1, 2)),
            artifact("d", utc(2023, 1, 1), pinned=True),
        ]
        policy = RetentionPolicy(daily=1)
        plans = {plan_retention(iter(p), policy) for p in itertools.permutations(items)}
        self.assertEqual(len(plans), 1)

    def test_large_sizes_are_summed_exactly(self) -> None:
        huge = 2**63
        items = [artifact(f"a{i}", utc(2024, 1, 1, i), huge + i) for i in range(3)]
        plan = plan_retention(items, NO_RULES)
        self.assertEqual(plan.reclaimed_bytes, 3 * huge + 3)

    def test_to_dict_is_json_serializable(self) -> None:
        items = [
            artifact("bücket/1", utc(2024, 1, 1), 5),
            artifact("new", utc(2024, 1, 2), 7, pinned=True),
        ]
        payload = plan_retention(items, RetentionPolicy()).to_dict()
        self.assertEqual(
            json.loads(json.dumps(payload)),
            {
                "keep": [
                    {
                        "artifact_id": "new",
                        "created_at": "2024-01-02T00:00:00+00:00",
                        "pinned": True,
                        "reasons": ["pinned", "latest"],
                        "size_bytes": 7,
                    }
                ],
                "prune": [
                    {
                        "artifact_id": "bücket/1",
                        "created_at": "2024-01-01T00:00:00+00:00",
                        "pinned": False,
                        "size_bytes": 5,
                    }
                ],
                "reclaimed_bytes": 5,
                "retained_bytes": 7,
            },
        )

    def test_rejects_duplicate_ids(self) -> None:
        items = [artifact("a", utc(2024, 1, 1)), artifact("a", utc(2024, 1, 2))]
        with self.assertRaisesRegex(RetentionError, "duplicate artifact id: 'a'"):
            plan_retention(items, RetentionPolicy())

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaisesRegex(RetentionError, "expected BuildArtifact, got dict"):
            plan_retention([{"artifact_id": "a"}], RetentionPolicy())
        with self.assertRaisesRegex(RetentionError, "expected RetentionPolicy, got dict"):
            plan_retention([], {"daily": 1})


class TestVerifyPlan(unittest.TestCase):
    def setUp(self) -> None:
        self.old = artifact("old", utc(2024, 1, 1))
        self.new = artifact("new", utc(2024, 1, 2))

    def test_accepts_planned_result(self) -> None:
        plan = plan_retention([self.old, self.new], RetentionPolicy())
        self.assertIsNone(verify_plan(plan))

    def test_rejects_pruning_a_pinned_artifact(self) -> None:
        pinned = artifact("rel", utc(2020, 1, 1), pinned=True)
        with self.assertRaisesRegex(RetentionSafetyError, r"'rel' \(pinned\)"):
            RetentionPlan(NO_RULES, keep=(), prune=(self.new, pinned))

    def test_rejects_pruning_the_latest_floor(self) -> None:
        kept = KeptArtifact(self.old, ("latest",))
        with self.assertRaisesRegex(RetentionSafetyError, r"'new' \(latest\)"):
            RetentionPlan(RetentionPolicy(), keep=(kept,), prune=(self.new,))

    def test_rejects_pruning_a_bucket_winner(self) -> None:
        for period in ("hourly", "daily", "weekly", "monthly"):
            policy = RetentionPolicy(**{period: 1}, min_latest=0)
            with self.subTest(period=period):
                with self.assertRaisesRegex(RetentionSafetyError, rf"'new' \({period}\)"):
                    RetentionPlan(policy, keep=(), prune=(self.new, self.old))

    def test_rejects_artifact_in_both_sets(self) -> None:
        kept = KeptArtifact(self.old, ("latest",))
        with self.assertRaisesRegex(RetentionSafetyError, "'old' is listed more than once"):
            RetentionPlan(NO_RULES, keep=(kept,), prune=(self.old,))

    def test_no_protected_artifact_is_pruned_across_policies(self) -> None:
        items = [
            artifact(f"a{i:02}", utc(2024, 1, 1) + timedelta(hours=17 * i), i, pinned=i % 7 == 0)
            for i in range(60)
        ]
        newest_first = [item.artifact_id for item in reversed(items)]
        pinned = {item.artifact_id for item in items if item.pinned}
        total = sum(item.size_bytes for item in items)
        for counts in itertools.product((0, 1, 4), repeat=5):
            with self.subTest(counts=counts):
                policy = RetentionPolicy(*counts)
                plan = plan_retention(items, policy)
                pruned = set(pruned_ids(plan))
                protected = pinned | set(newest_first[: policy.min_latest])
                self.assertFalse(pruned & protected)
                self.assertEqual(pruned | set(kept_ids(plan)), set(newest_first))
                self.assertEqual(plan.reclaimed_bytes + plan.retained_bytes, total)


if __name__ == "__main__":
    unittest.main()
