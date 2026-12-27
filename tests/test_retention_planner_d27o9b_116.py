from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d27o9b_116 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


def test_hourly_keeps_newest_per_hour():
    arts = [
        art("a", BASE.replace(hour=10, minute=5)),
        art("b", BASE.replace(hour=10, minute=50)),
        art("c", BASE.replace(hour=11, minute=0)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2))
    assert names(plan.keep) == {"b", "c"}
    assert names(plan.prune) == {"a"}


def test_daily_keeps_newest_per_day_for_count():
    arts = [
        art("d1a", datetime(2026, 3, 1, 1, tzinfo=UTC)),
        art("d1b", datetime(2026, 3, 1, 23, tzinfo=UTC)),
        art("d2", datetime(2026, 3, 2, 9, tzinfo=UTC)),
        art("d3", datetime(2026, 3, 3, 9, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2))
    assert names(plan.keep) == {"d2", "d3"}
    assert names(plan.prune) == {"d1a", "d1b"}


def test_weekly_uses_iso_weeks_across_year_boundary():
    # 2026-12-28 (Mon) and 2027-01-01 (Fri) are ISO week 2026-W53 vs 2026-W53?
    # 2027-01-01 belongs to ISO week 2026-W53, 2027-01-04 to 2027-W01.
    arts = [
        art("w53_mon", datetime(2026, 12, 28, 8, tzinfo=UTC)),
        art("w53_fri", datetime(2027, 1, 1, 8, tzinfo=UTC)),
        art("w01_mon", datetime(2027, 1, 4, 8, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=1))
    assert names(plan.keep) == {"w01_mon"}
    plan = plan_retention(arts, RetentionPolicy(weekly=2))
    assert names(plan.keep) == {"w01_mon", "w53_fri"}
    assert names(plan.prune) == {"w53_mon"}


def test_monthly_bucket_boundary_at_month_end_utc():
    arts = [
        art("jan31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
        art("feb01", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2))
    assert names(plan.keep) == {"jan31", "feb01"}
    plan = plan_retention(arts, RetentionPolicy(monthly=1))
    assert names(plan.keep) == {"feb01"}
    assert names(plan.prune) == {"jan31"}


def test_timezone_aware_non_utc_is_bucketed_in_utc():
    plus2 = timezone(timedelta(hours=2))
    # 2026-03-02 01:30 at +02:00 is 2026-03-01 23:30 UTC -> day of March 1.
    arts = [
        art("late_mar1", datetime(2026, 3, 1, 15, 0, tzinfo=UTC)),
        art("shifted", datetime(2026, 3, 2, 1, 30, tzinfo=plus2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1))
    # "shifted" is 23:30 UTC on Mar 1, later than 15:00 UTC on Mar 1.
    assert names(plan.keep) == {"shifted"}
    assert names(plan.prune) == {"late_mar1"}


def test_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="naive"):
        plan_retention(
            [art("x", datetime(2026, 1, 1))], RetentionPolicy(daily=1)
        )


def test_zero_counts_still_keep_latest_n_floor():
    arts = [art(f"n{i}", BASE + timedelta(days=i), size=5) for i in range(4)]
    plan = plan_retention(arts, RetentionPolicy(latest_min=2))
    assert names(plan.keep) == {"n2", "n3"}
    assert names(plan.prune) == {"n0", "n1"}


def test_zero_counts_no_floor_prunes_everything():
    arts = [art("a", BASE), art("b", BASE - timedelta(days=1), size=7)]
    plan = plan_retention(arts)
    assert plan.keep == ()
    assert names(plan.prune) == {"a", "b"}
    assert plan.reclaimed_bytes == 17


def test_pinned_artifacts_always_kept_even_with_zero_counts():
    arts = [
        art("old_pinned", BASE - timedelta(days=400), size=100, pinned=True),
        art("old", BASE - timedelta(days=400, hours=1), size=50),
    ]
    plan = plan_retention(arts, RetentionPolicy())
    assert names(plan.keep) == {"old_pinned"}
    assert names(plan.prune) == {"old"}
    assert plan.reclaimed_bytes == 50


def test_pinned_artifact_does_not_consume_bucket_slot_incorrectly():
    arts = [
        art("pin", datetime(2026, 3, 1, 10, tzinfo=UTC), pinned=True),
        art("other", datetime(2026, 3, 1, 9, tzinfo=UTC), size=3),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1))
    assert names(plan.keep) == {"pin"}
    assert names(plan.prune) == {"other"}


def test_pinned_is_never_in_prune_across_policies():
    arts = [
        art(f"p{i}", BASE - timedelta(hours=i), size=1, pinned=(i % 3 == 0))
        for i in range(12)
    ]
    for policy in (
        RetentionPolicy(),
        RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1),
        RetentionPolicy(latest_min=1),
    ):
        plan = plan_retention(arts, policy)
        assert all(not a.pinned for a in plan.prune)
        assert names(plan.keep) | names(plan.prune) == names(arts)
        assert names(plan.keep) & names(plan.prune) == set()


def test_reclaimed_bytes_sums_pruned_sizes_only():
    arts = [
        art("a", BASE, size=1000),
        art("b", BASE - timedelta(days=1), size=250),
        art("c", BASE - timedelta(days=2), size=40, pinned=True),
    ]
    plan = plan_retention(arts, RetentionPolicy(latest_min=1))
    assert names(plan.prune) == {"b"}
    assert plan.reclaimed_bytes == 250


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("a", BASE, size=10)]
    plan = plan_retention(arts, RetentionPolicy(latest_min=1))
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_empty_input_returns_empty_plan():
    plan = plan_retention([], RetentionPolicy(daily=3, latest_min=2))
    assert plan.keep == ()
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_tuple_input_accepted():
    plan = plan_retention((art("a", BASE),), RetentionPolicy(latest_min=1))
    assert names(plan.keep) == {"a"}


def test_negative_count_rejected():
    with pytest.raises(ValueError, match="hourly"):
        plan_retention([art("a", BASE)], RetentionPolicy(hourly=-1))
    with pytest.raises(ValueError, match="latest_min"):
        plan_retention([art("a", BASE)], RetentionPolicy(latest_min=-1))


def test_non_int_count_rejected():
    with pytest.raises(TypeError):
        plan_retention([art("a", BASE)], RetentionPolicy(daily=1.5))
    with pytest.raises(TypeError):
        plan_retention([art("a", BASE)], RetentionPolicy(weekly=True))


def test_negative_size_rejected():
    with pytest.raises(ValueError, match="size_bytes"):
        plan_retention([art("a", BASE, size=-1)])


def test_non_int_size_rejected():
    with pytest.raises(TypeError, match="size_bytes"):
        plan_retention([art("a", BASE, size=1.0)])


def test_deterministic_tie_break_by_name():
    same = datetime(2026, 5, 5, 5, 5, tzinfo=UTC)
    arts = [art("b", same), art("a", same)]
    plan = plan_retention(arts, RetentionPolicy(hourly=1))
    assert [a.name for a in plan.keep] == ["b"]
    assert [a.name for a in plan.prune] == ["a"]
