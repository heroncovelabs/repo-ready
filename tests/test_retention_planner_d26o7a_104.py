from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7a_104 import (
    Artifact,
    RetentionPlan,
    RetentionPlanError,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def test_hourly_tier_keeps_newest_per_hour_bucket():
    base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
    arts = [
        art("h12a", base + timedelta(minutes=5)),
        art("h12b", base + timedelta(minutes=40)),  # newest in 12:xx bucket
        art("h11", base - timedelta(hours=1)),
        art("h10", base - timedelta(hours=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert set(plan.keep) == {"h12b", "h11"}
    assert set(plan.prune) == {"h12a", "h10"}


def test_daily_tier_keeps_newest_per_day():
    arts = [
        art("d3", datetime(2024, 3, 3, 9, tzinfo=UTC)),
        art("d2b", datetime(2024, 3, 2, 18, tzinfo=UTC)),
        art("d2a", datetime(2024, 3, 2, 6, tzinfo=UTC)),
        art("d1", datetime(2024, 3, 1, 6, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert set(plan.keep) == {"d3", "d2b"}


def test_weekly_tier_uses_iso_weeks_starting_monday():
    # 2024-03-03 is a Sunday (end of ISO week 9); 2024-03-04 is Monday (week 10).
    arts = [
        art("mon_w10", datetime(2024, 3, 4, 0, tzinfo=UTC)),
        art("sun_w9", datetime(2024, 3, 3, 23, 59, tzinfo=UTC)),
        art("sun_w9_early", datetime(2024, 3, 3, 1, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert plan.keep == ("mon_w10",)
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert set(plan.keep) == {"mon_w10", "sun_w9"}


def test_monthly_tier_boundary_at_month_end():
    arts = [
        art("feb29", datetime(2024, 2, 29, 23, 59, 59, tzinfo=UTC)),
        art("mar1", datetime(2024, 3, 1, 0, 0, 0, tzinfo=UTC)),
        art("feb1", datetime(2024, 2, 1, 0, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert set(plan.keep) == {"mar1", "feb29"}
    assert plan.prune == ("feb1",)


def test_day_boundary_midnight_utc_starts_new_bucket():
    arts = [
        art("late", datetime(2024, 5, 5, 23, 59, 59, 999999, tzinfo=UTC)),
        art("early", datetime(2024, 5, 6, 0, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert set(plan.keep) == {"late", "early"}


def test_timezone_aware_non_utc_timestamp_is_normalised_to_utc():
    plus2 = timezone(timedelta(hours=2))
    # 00:30 at UTC+2 is 22:30 the previous day in UTC.
    a = art("local", datetime(2024, 6, 2, 0, 30, tzinfo=plus2))
    assert a.created_at == datetime(2024, 6, 1, 22, 30, tzinfo=UTC)
    assert a.created_at.utcoffset() == timedelta(0)
    # Same instant in UTC and in UTC+2 land in the same daily bucket.
    other = art("utc", datetime(2024, 6, 1, 22, 45, tzinfo=UTC))
    plan = plan_retention([a, other], RetentionPolicy(daily=1, min_latest=0))
    assert plan.keep == ("utc",)
    assert plan.prune == ("local",)


def test_naive_timestamp_is_rejected():
    with pytest.raises(RetentionPlanError):
        Artifact(name="naive", created_at=datetime(2024, 1, 1), size_bytes=1)


def test_min_latest_floor_kept_when_all_counts_zero():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art(f"a{i}", base + timedelta(days=i), size=5) for i in range(4)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=2))
    assert set(plan.keep) == {"a3", "a2"}
    assert set(plan.prune) == {"a1", "a0"}


def test_zero_counts_and_zero_floor_prune_everything_unpinned():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art("x", base, size=7), art("y", base + timedelta(days=1), size=3)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert set(plan.prune) == {"x", "y"}


def test_pinned_artifact_survives_zero_retention():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [
        art("old_pinned", base, pinned=True),
        art("old", base + timedelta(days=1)),
        art("new", base + timedelta(days=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert "old_pinned" in plan.keep
    assert "old_pinned" in plan.protected
    assert set(plan.prune) == {"old"}


def test_pinned_override_keeps_artifact_outside_all_buckets():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [
        art("pin", base, pinned=True),
        art("mid", base + timedelta(days=10)),
        art("new", base + timedelta(days=20)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert set(plan.keep) == {"pin", "new"}
    assert plan.prune == ("mid",)


def test_reclaimed_bytes_sums_only_pruned_sizes():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [
        art("keep_big", base + timedelta(days=5), size=1000),
        art("prune_a", base, size=300),
        art("prune_b", base + timedelta(days=1), size=200),
        art("pinned_big", base + timedelta(days=2), size=5000, pinned=True),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert set(plan.prune) == {"prune_a", "prune_b"}
    assert plan.reclaimed_bytes == 500


def test_reclaimed_bytes_zero_when_nothing_pruned():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art("only", base, size=42)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_verify_plan_rejects_deleting_pinned_artifact():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art("pin", base, pinned=True), art("new", base + timedelta(days=1))]
    bad = RetentionPlan(keep=("new",), prune=("pin",), reclaimed_bytes=10)
    with pytest.raises(RetentionPlanError):
        verify_plan(bad, arts)


def test_verify_plan_rejects_deleting_protected_floor_artifact():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art("a", base, size=4), art("b", base + timedelta(days=1), size=4)]
    bad = RetentionPlan(keep=("a",), prune=("b",), reclaimed_bytes=4, protected=frozenset({"b"}))
    with pytest.raises(RetentionPlanError):
        verify_plan(bad, arts)


def test_verify_plan_rejects_wrong_reclaimed_bytes():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art("a", base, size=4), art("b", base + timedelta(days=1), size=9)]
    bad = RetentionPlan(keep=("b",), prune=("a",), reclaimed_bytes=99)
    with pytest.raises(RetentionPlanError):
        verify_plan(bad, arts)


def test_duplicate_names_rejected():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    with pytest.raises(RetentionPlanError):
        plan_retention([art("a", base), art("a", base)], RetentionPolicy())


def test_negative_count_rejected():
    with pytest.raises(RetentionPlanError):
        RetentionPolicy(daily=-1)


def test_negative_size_rejected():
    with pytest.raises(RetentionPlanError):
        Artifact(name="a", created_at=datetime(2024, 1, 1, tzinfo=UTC), size_bytes=-1)
