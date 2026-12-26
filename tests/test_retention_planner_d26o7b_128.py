from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7b_128 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, ts, size=0, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


# --- C1: GFS classification ------------------------------------------------

def test_hourly_keeps_newest_per_hour_for_n_hours():
    base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
    arts = [
        art("h12b", base + timedelta(minutes=30)),
        art("h12a", base),
        art("h11", base - timedelta(hours=1)),
        art("h10", base - timedelta(hours=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h12b", "h11"}
    assert names(plan.prune) == {"h12a", "h10"}


def test_daily_keeps_newest_per_day():
    arts = [
        art("d3a", datetime(2024, 3, 3, 1, tzinfo=UTC)),
        art("d3b", datetime(2024, 3, 3, 23, tzinfo=UTC)),
        art("d2", datetime(2024, 3, 2, 9, tzinfo=UTC)),
        art("d1", datetime(2024, 3, 1, 9, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"d3b", "d2"}


def test_weekly_uses_iso_weeks():
    # 2024-03-04 (Mon) and 2024-03-10 (Sun) share ISO week 10; 2024-03-11 is week 11.
    arts = [
        art("w11", datetime(2024, 3, 11, 8, tzinfo=UTC)),
        art("w10-sun", datetime(2024, 3, 10, 20, tzinfo=UTC)),
        art("w10-mon", datetime(2024, 3, 4, 8, tzinfo=UTC)),
        art("w9", datetime(2024, 3, 3, 8, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"w11", "w10-sun"}


def test_monthly_keeps_newest_per_month():
    arts = [
        art("jan-late", datetime(2024, 1, 31, 23, tzinfo=UTC)),
        art("jan-early", datetime(2024, 1, 1, 0, tzinfo=UTC)),
        art("dec", datetime(2023, 12, 15, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"jan-late", "dec"}


def test_levels_combine_as_union_with_reasons():
    base = datetime(2024, 3, 10, 12, tzinfo=UTC)
    arts = [art(f"a{i}", base - timedelta(hours=i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=1, min_latest=0))
    assert names(plan.keep) == {"a0", "a1"}
    assert plan.reasons["a0"] == ("daily", "hourly")


def test_zero_counts_with_floor_zero_prunes_everything_unpinned():
    arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC)), art("b", datetime(2024, 1, 2, tzinfo=UTC))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert names(plan.prune) == {"a", "b"}


def test_default_policy_is_valid():
    arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC))]
    plan = plan_retention(arts)
    assert names(plan.keep) == {"a"}


# --- C2: pinned overrides and latest-N floor --------------------------------

def test_pinned_artifact_kept_even_with_zero_counts():
    arts = [
        art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
        art("old", datetime(2020, 1, 2, tzinfo=UTC)),
        art("new", datetime(2024, 1, 2, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert names(plan.keep) == {"old-pinned", "new"}
    assert names(plan.prune) == {"old"}
    assert plan.reasons["old-pinned"] == ("pinned",)


def test_latest_n_floor_kept_with_zero_counts():
    arts = [art(f"a{i}", datetime(2024, 1, 1 + i, tzinfo=UTC)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=3))
    assert names(plan.keep) == {"a4", "a3", "a2"}
    assert names(plan.prune) == {"a1", "a0"}
    assert plan.reasons["a4"] == ("latest",)


def test_latest_floor_larger_than_inventory_keeps_all():
    arts = [art("only", datetime(2024, 1, 1, tzinfo=UTC))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=10))
    assert names(plan.keep) == {"only"}
    assert plan.prune == ()


def test_pinned_and_latest_both_recorded():
    arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC), pinned=True)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reasons["a"] == ("latest", "pinned")


def test_no_pinned_artifact_is_ever_pruned():
    base = datetime(2024, 6, 1, tzinfo=UTC)
    arts = [art(f"p{i}", base - timedelta(days=i * 40), pinned=(i % 3 == 0)) for i in range(12)]
    plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=4))
    pinned = {a.name for a in arts if a.pinned}
    latest = {a.name for a in sorted(arts, key=lambda a: a.created_at, reverse=True)[:4]}
    assert pinned and latest
    assert pinned.isdisjoint(names(plan.prune))
    assert latest.isdisjoint(names(plan.prune))
    assert pinned | latest <= names(plan.keep)


# --- C4: timezone handling ---------------------------------------------------

def test_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact(name="x", created_at=datetime(2024, 1, 1))


def test_non_utc_offset_normalised_for_bucketing():
    # 2024-03-10 01:30 at UTC+05:00 is 2024-03-09 20:30 UTC -> day 2024-03-09.
    tz = timezone(timedelta(hours=5))
    arts = [
        art("local-0130", datetime(2024, 3, 10, 1, 30, tzinfo=tz)),
        art("utc-0900-same-day", datetime(2024, 3, 9, 9, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    # Both fall on UTC day 2024-03-09; 20:30 UTC is later than 09:00 UTC.
    assert names(plan.keep) == {"local-0130"}


def test_offset_timestamp_sorted_by_instant_not_wall_clock():
    tz = timezone(timedelta(hours=-8))
    # 23:00 at UTC-8 on 3/9 is 07:00 UTC on 3/10, earlier than 08:00 UTC.
    arts = [
        art("late-wallclock", datetime(2024, 3, 9, 23, 0, tzinfo=tz)),  # 2024-03-10 07:00 UTC
        art("utc-0800", datetime(2024, 3, 10, 8, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert names(plan.keep) == {"utc-0800"}


def test_day_boundary_at_utc_midnight():
    arts = [
        art("before", datetime(2024, 3, 9, 23, 59, 59, tzinfo=UTC)),
        art("at", datetime(2024, 3, 10, 0, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"before", "at"}
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"at"}


# --- bucket boundaries -------------------------------------------------------

def test_hour_boundary():
    arts = [
        art("h10-59", datetime(2024, 5, 1, 10, 59, tzinfo=UTC)),
        art("h11-00", datetime(2024, 5, 1, 11, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
    assert names(plan.keep) == {"h11-00"}
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h10-59", "h11-00"}


def test_month_boundary_year_rollover():
    arts = [
        art("dec-31", datetime(2023, 12, 31, 23, tzinfo=UTC)),
        art("jan-01", datetime(2024, 1, 1, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"dec-31", "jan-01"}


def test_iso_week_year_boundary():
    # 2024-12-30 is ISO week 1 of 2025; 2024-12-29 is week 52 of 2024.
    arts = [
        art("w1-2025", datetime(2024, 12, 30, tzinfo=UTC)),
        art("w52-2024", datetime(2024, 12, 29, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"w1-2025", "w52-2024"}
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert names(plan.keep) == {"w1-2025"}


# --- C3: byte reclamation and validation ------------------------------------

def test_reclaimed_bytes_sums_pruned_only():
    arts = [
        art("new", datetime(2024, 1, 3, tzinfo=UTC), size=100),
        art("mid", datetime(2024, 1, 2, tzinfo=UTC), size=200),
        art("old", datetime(2024, 1, 1, tzinfo=UTC), size=400),
        art("pinned-old", datetime(2023, 1, 1, tzinfo=UTC), size=800, pinned=True),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert names(plan.prune) == {"mid", "old"}
    assert plan.reclaimed_bytes == 600


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC), size=50)]
    assert plan_retention(arts).reclaimed_bytes == 0


def test_reclaimed_bytes_empty_inventory():
    plan = plan_retention([])
    assert plan.keep == () and plan.prune == () and plan.reclaimed_bytes == 0


def test_keep_and_prune_partition_inventory_without_overlap():
    base = datetime(2024, 2, 1, tzinfo=UTC)
    arts = [art(f"x{i}", base - timedelta(hours=7 * i), size=i) for i in range(30)]
    plan = plan_retention(arts, RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=1, min_latest=2))
    assert names(plan.keep).isdisjoint(names(plan.prune))
    assert names(plan.keep) | names(plan.prune) == names(arts)
    assert plan.reclaimed_bytes == sum(a.size_bytes for a in plan.prune)


def test_negative_size_rejected():
    with pytest.raises(ValueError, match="size_bytes"):
        Artifact(name="x", created_at=datetime(2024, 1, 1, tzinfo=UTC), size_bytes=-1)


def test_negative_policy_count_rejected():
    with pytest.raises(ValueError, match="monthly"):
        RetentionPolicy(monthly=-1)


def test_duplicate_names_rejected():
    ts = datetime(2024, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="unique"):
        plan_retention([art("dup", ts), art("dup", ts)])
