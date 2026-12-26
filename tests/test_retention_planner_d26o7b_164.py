from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7b_164 import (
    Artifact,
    RetentionError,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, when, size=0, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


# --- C1: GFS classification -------------------------------------------------

def test_hourly_keeps_newest_per_hour_for_n_hours():
    base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
    arts = [
        art("h12a", base),
        art("h12b", base + timedelta(minutes=30)),
        art("h11", base - timedelta(hours=1)),
        art("h10", base - timedelta(hours=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h12b", "h11"}
    assert names(plan.prune) == {"h12a", "h10"}


def test_daily_keeps_newest_per_utc_day():
    arts = [
        art("d3", datetime(2024, 3, 3, 9, tzinfo=UTC)),
        art("d2a", datetime(2024, 3, 2, 1, tzinfo=UTC)),
        art("d2b", datetime(2024, 3, 2, 23, tzinfo=UTC)),
        art("d1", datetime(2024, 3, 1, 5, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"d3", "d2b"}
    assert names(plan.prune) == {"d2a", "d1"}


def test_weekly_uses_iso_weeks_starting_monday():
    # 2024-03-04 is a Monday (ISO week 10); 2024-03-03 is Sunday (week 9).
    arts = [
        art("mon_w10", datetime(2024, 3, 4, 0, 0, tzinfo=UTC)),
        art("sun_w9", datetime(2024, 3, 3, 23, 59, tzinfo=UTC)),
        art("mon_w9", datetime(2024, 2, 26, 8, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"mon_w10", "sun_w9"}
    assert names(plan.prune) == {"mon_w9"}


def test_monthly_keeps_newest_per_calendar_month():
    arts = [
        art("mar", datetime(2024, 3, 31, 22, tzinfo=UTC)),
        art("feb_late", datetime(2024, 2, 29, 20, tzinfo=UTC)),
        art("feb_early", datetime(2024, 2, 1, 2, tzinfo=UTC)),
        art("jan", datetime(2024, 1, 15, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"mar", "feb_late"}
    assert names(plan.prune) == {"feb_early", "jan"}


def test_union_of_granularities_keeps_artifact_once():
    base = datetime(2024, 3, 10, 12, tzinfo=UTC)
    arts = [art(f"a{i}", base - timedelta(days=i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(daily=2, weekly=2, monthly=1, min_latest=0))
    # a0 (Mar 10) and a1 (Mar 9) are the two newest days; a0 also covers
    # the current ISO week and month, so it is kept exactly once.
    assert names(plan.keep) == {"a0", "a1"}
    assert len(plan.keep) == 2
    assert "daily:2024-03-10" in plan.reasons["a0"]


def test_empty_input_produces_empty_plan():
    plan = plan_retention([], RetentionPolicy(daily=3))
    assert plan.keep == () and plan.prune == () and plan.reclaimed_bytes == 0


# --- Timezone handling -------------------------------------------------------

def test_offset_timestamps_are_normalised_to_utc_for_bucketing():
    plus2 = timezone(timedelta(hours=2))
    # 2024-03-10 01:30+02:00 == 2024-03-09 23:30 UTC -> UTC day 2024-03-09
    arts = [
        art("late_utc_9", datetime(2024, 3, 9, 23, 45, tzinfo=UTC)),
        art("local_10", datetime(2024, 3, 10, 1, 30, tzinfo=plus2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    # Both fall on UTC 2024-03-09, so only the newest (23:45 UTC) survives.
    assert names(plan.keep) == {"late_utc_9"}
    assert names(plan.prune) == {"local_10"}


def test_naive_datetime_is_rejected():
    with pytest.raises(RetentionError, match="timezone-aware"):
        plan_retention([art("x", datetime(2024, 1, 1))], RetentionPolicy())


# --- Bucket boundaries -------------------------------------------------------

def test_hour_boundary_splits_buckets():
    arts = [
        art("end_h10", datetime(2024, 5, 1, 10, 59, 59, tzinfo=UTC)),
        art("start_h11", datetime(2024, 5, 1, 11, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"end_h10", "start_h11"}


def test_day_boundary_is_utc_midnight():
    arts = [
        art("prev_day", datetime(2024, 5, 1, 23, 59, 59, tzinfo=UTC)),
        art("next_day", datetime(2024, 5, 2, 0, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"prev_day", "next_day"}


def test_year_boundary_for_iso_week_and_month():
    # 2024-12-31 is a Tuesday in ISO week 2025-W01; 2025-01-01 is also W01.
    arts = [
        art("dec31", datetime(2024, 12, 31, 12, tzinfo=UTC)),
        art("jan1", datetime(2025, 1, 1, 12, tzinfo=UTC)),
    ]
    weekly = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert names(weekly.keep) == {"jan1"}
    monthly = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(monthly.keep) == {"dec31", "jan1"}


def test_leap_day_is_its_own_daily_bucket():
    arts = [
        art("feb28", datetime(2024, 2, 28, 12, tzinfo=UTC)),
        art("feb29", datetime(2024, 2, 29, 12, tzinfo=UTC)),
        art("mar1", datetime(2024, 3, 1, 12, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=3, min_latest=0))
    assert names(plan.keep) == {"feb28", "feb29", "mar1"}


# --- C2: pins and latest-N floor --------------------------------------------

def test_pinned_artifact_survives_zero_retention():
    arts = [
        art("old_pinned", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
        art("old", datetime(2020, 1, 2, tzinfo=UTC)),
        art("new", datetime(2024, 1, 1, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert "old_pinned" in names(plan.keep)
    assert "old_pinned" in names(plan.protected)
    assert names(plan.prune) == {"old"}


def test_pinned_artifact_not_counted_against_retention_buckets_but_kept():
    base = datetime(2024, 6, 1, tzinfo=UTC)
    arts = [
        art("newest", base),
        art("pin_older", base - timedelta(days=1), pinned=True),
        art("older", base - timedelta(days=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"newest", "pin_older"}
    assert names(plan.prune) == {"older"}


def test_latest_n_floor_protects_with_all_counts_zero():
    arts = [art(f"a{i}", datetime(2024, 1, i + 1, tzinfo=UTC)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=3))
    assert names(plan.keep) == {"a2", "a3", "a4"}
    assert names(plan.prune) == {"a0", "a1"}
    assert names(plan.protected) == {"a2", "a3", "a4"}


def test_all_zero_policy_still_keeps_single_latest():
    arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC)), art("b", datetime(2024, 1, 2, tzinfo=UTC))]
    plan = plan_retention(arts, RetentionPolicy())
    assert names(plan.keep) == {"b"}
    assert names(plan.prune) == {"a"}


def test_min_latest_zero_with_zero_counts_prunes_everything_unpinned():
    arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC)), art("b", datetime(2024, 1, 2, tzinfo=UTC))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert names(plan.prune) == {"a", "b"}


def test_pinned_and_latest_never_appear_in_prune():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art(f"p{i}", base + timedelta(hours=i), pinned=(i % 3 == 0)) for i in range(12)]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, min_latest=2))
    pruned = names(plan.prune)
    for a in arts:
        if a.pinned:
            assert a.name not in pruned
    assert {"p10", "p11"}.isdisjoint(pruned)


# --- C3: byte reclamation and invariants ------------------------------------

def test_reclaimed_bytes_sums_only_pruned_artifacts():
    arts = [
        art("old", datetime(2024, 1, 1, tzinfo=UTC), size=1_000),
        art("pinned_old", datetime(2023, 1, 1, tzinfo=UTC), size=5_000, pinned=True),
        art("mid", datetime(2024, 1, 2, tzinfo=UTC), size=250),
        art("new", datetime(2024, 1, 3, tzinfo=UTC), size=10_000),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 1_000 + 250
    assert plan.kept_bytes == 5_000 + 10_000
    assert plan.reclaimed_bytes + plan.kept_bytes == sum(a.size_bytes for a in arts)


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("only", datetime(2024, 1, 1, tzinfo=UTC), size=42)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 0
    assert plan.kept_bytes == 42


def test_keep_and_prune_partition_all_inputs_with_no_overlap():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art(f"x{i}", base + timedelta(days=i * 3), size=i) for i in range(20)]
    plan = plan_retention(arts, RetentionPolicy(daily=2, weekly=2, monthly=1, min_latest=2))
    assert names(plan.keep).isdisjoint(names(plan.prune))
    assert names(plan.keep) | names(plan.prune) == names(arts)


def test_no_protected_artifact_marked_for_deletion_under_stress():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [
        art(f"s{i}", base + timedelta(hours=7 * i), size=i + 1, pinned=(i in (0, 5, 9)))
        for i in range(40)
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=4))
    pruned = names(plan.prune)
    assert {"s0", "s5", "s9"}.isdisjoint(pruned)
    assert {"s36", "s37", "s38", "s39"}.isdisjoint(pruned)
    assert names(plan.protected) >= {"s0", "s5", "s9", "s36", "s37", "s38", "s39"}


def test_reasons_record_why_each_kept_artifact_survived():
    base = datetime(2024, 1, 1, 10, tzinfo=UTC)
    arts = [art("a", base), art("b", base + timedelta(days=1), pinned=True)]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=1))
    assert "pinned" in plan.reasons["b"]
    assert "latest" in plan.reasons["b"]
    assert any(r.startswith("daily:") for r in plan.reasons["b"])


# --- Input validation --------------------------------------------------------

def test_duplicate_names_rejected():
    when = datetime(2024, 1, 1, tzinfo=UTC)
    with pytest.raises(RetentionError, match="duplicate"):
        plan_retention([art("x", when), art("x", when)], RetentionPolicy())


def test_negative_policy_count_rejected():
    with pytest.raises(RetentionError):
        plan_retention([], RetentionPolicy(daily=-1))


def test_negative_size_rejected():
    with pytest.raises(RetentionError, match="size_bytes"):
        plan_retention([art("x", datetime(2024, 1, 1, tzinfo=UTC), size=-1)], RetentionPolicy())
