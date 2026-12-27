from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d27o9b_028 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def ts(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def names(artifacts) -> set[str]:
    return {a.name for a in artifacts}


# --- C1: classification by GFS tier counts ---------------------------------

def test_hourly_keeps_newest_per_hour_for_n_hours():
    arts = [
        Artifact("h10a", ts(2024, 1, 1, 10, 5), 1),
        Artifact("h10b", ts(2024, 1, 1, 10, 50), 1),
        Artifact("h09", ts(2024, 1, 1, 9, 30), 1),
        Artifact("h08", ts(2024, 1, 1, 8, 0), 1),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h10b", "h09"}
    assert names(plan.prune) == {"h10a", "h08"}


def test_daily_keeps_newest_per_day():
    arts = [
        Artifact("d3", ts(2024, 3, 3, 1), 1),
        Artifact("d2a", ts(2024, 3, 2, 1), 1),
        Artifact("d2b", ts(2024, 3, 2, 23), 1),
        Artifact("d1", ts(2024, 3, 1, 12), 1),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"d3", "d2b"}
    assert names(plan.prune) == {"d2a", "d1"}


def test_weekly_keeps_newest_per_iso_week():
    # 2024-01-01 (Mon) and 2024-01-07 (Sun) are ISO week 1; 2024-01-08 is week 2.
    arts = [
        Artifact("w2", ts(2024, 1, 8, 9), 1),
        Artifact("w1a", ts(2024, 1, 1, 9), 1),
        Artifact("w1b", ts(2024, 1, 7, 9), 1),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert names(plan.keep) == {"w2"}
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"w2", "w1b"}


def test_monthly_keeps_newest_per_month():
    arts = [
        Artifact("jan", ts(2024, 1, 31, 23), 1),
        Artifact("feb", ts(2024, 2, 1, 0), 1),
        Artifact("feb_late", ts(2024, 2, 28, 12), 1),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"feb_late", "jan"}
    assert names(plan.prune) == {"feb"}


def test_tiers_union_and_reasons_recorded():
    arts = [
        Artifact("new", ts(2024, 6, 10, 12), 1),
        Artifact("older_same_day", ts(2024, 6, 10, 1), 1),
        Artifact("prior_day", ts(2024, 6, 9, 12), 1),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=2, min_latest=0))
    assert names(plan.keep) == {"new", "prior_day"}
    assert plan.reasons["new"] == ("hourly", "daily")
    assert plan.reasons["prior_day"] == ("daily",)


def test_empty_input_yields_empty_plan():
    plan = plan_retention([], RetentionPolicy(daily=3))
    assert plan.keep == () and plan.prune == () and plan.reclaimed_bytes == 0


# --- C4: timezone-aware UTC timestamps --------------------------------------

def test_naive_timestamp_is_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact("x", datetime(2024, 1, 1, 0, 0), 1)


def test_non_utc_timestamps_are_bucketed_in_utc():
    plus2 = timezone(timedelta(hours=2))
    # 2024-01-01 01:30 at UTC+2 is 2023-12-31 23:30 UTC, so its UTC day is Dec 31.
    local_jan1 = Artifact("local_jan1", datetime(2024, 1, 1, 1, 30, tzinfo=plus2), 1)
    dec31_utc = Artifact("dec31_utc", ts(2023, 12, 31, 22, 0), 1)
    dec30_utc = Artifact("dec30_utc", ts(2023, 12, 30, 12, 0), 1)
    # UTC days: Dec 31 (local_jan1 is newest), Dec 30 -> dec31_utc is pruned.
    plan = plan_retention([local_jan1, dec31_utc, dec30_utc], RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"local_jan1", "dec30_utc"}
    assert names(plan.prune) == {"dec31_utc"}


def test_ordering_uses_instant_not_wall_clock():
    minus5 = timezone(timedelta(hours=-5))
    # 20:00 at UTC-5 == 01:00 UTC next day, which is newer than 23:30 UTC same day.
    a = Artifact("wall_clock_earlier", datetime(2024, 5, 1, 20, 0, tzinfo=minus5), 1)
    b = Artifact("utc_later_wallclock", datetime(2024, 5, 1, 23, 30, tzinfo=UTC), 1)
    plan = plan_retention([a, b], RetentionPolicy(hourly=1, min_latest=0))
    assert names(plan.keep) == {"wall_clock_earlier"}


# --- bucket boundaries -------------------------------------------------------

def test_hour_boundary_splits_buckets():
    arts = [
        Artifact("h10_59", ts(2024, 1, 1, 10, 59, 59), 1),
        Artifact("h11_00", ts(2024, 1, 1, 11, 0, 0), 1),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h10_59", "h11_00"}


def test_day_boundary_at_utc_midnight():
    arts = [
        Artifact("end_day", ts(2024, 1, 1, 23, 59, 59), 1),
        Artifact("start_day", ts(2024, 1, 2, 0, 0, 0), 1),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"end_day", "start_day"}


def test_week_boundary_is_iso_monday():
    # 2023-12-31 is Sunday (ISO week 52 of 2023); 2024-01-01 is Monday (ISO week 1 of 2024).
    arts = [
        Artifact("sun", ts(2023, 12, 31, 12), 1),
        Artifact("mon", ts(2024, 1, 1, 0), 1),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"sun", "mon"}


def test_month_boundary_and_year_rollover():
    arts = [
        Artifact("dec", ts(2023, 12, 31, 23, 59), 1),
        Artifact("jan", ts(2024, 1, 1, 0, 0), 1),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"dec", "jan"}
    plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
    assert names(plan.keep) == {"jan"}


# --- C2: pins and safety floor ----------------------------------------------

def test_zero_counts_keep_only_min_latest_floor():
    arts = [Artifact(f"a{i}", ts(2024, 1, i + 1), 10) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=2))
    assert names(plan.keep) == {"a4", "a3"}
    assert plan.reasons["a4"] == ("min_latest",)


def test_zero_counts_and_zero_floor_still_keep_pinned():
    arts = [
        Artifact("old_pinned", ts(2020, 1, 1), 7, pinned=True),
        Artifact("old", ts(2020, 1, 2), 3),
        Artifact("new", ts(2024, 1, 2), 5),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert names(plan.keep) == {"old_pinned"}
    assert plan.reasons["old_pinned"] == ("pinned",)
    assert names(plan.prune) == {"old", "new"}


def test_pinned_overrides_tier_counts_and_is_never_pruned():
    arts = [
        Artifact("pin_old", ts(2019, 1, 1), 100, pinned=True),
        Artifact("mid", ts(2021, 1, 1), 1),
        Artifact("new", ts(2024, 1, 1), 1),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert "pin_old" in names(plan.keep)
    assert "pin_old" not in names(plan.prune)
    assert names(plan.prune) == {"mid"}


def test_min_latest_floor_protects_newest_even_when_outside_tiers():
    arts = [
        Artifact("n1", ts(2024, 1, 1), 1),
        Artifact("n2", ts(2024, 1, 2), 1),
        Artifact("n3", ts(2024, 1, 3), 1),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=3, daily=1))
    assert names(plan.keep) == {"n1", "n2", "n3"}
    assert plan.prune == ()


def test_pinned_artifact_is_never_in_prune_across_policies():
    arts = [Artifact(f"p{i}", ts(2024, 1, 1 + i), i, pinned=(i % 2 == 0)) for i in range(6)]
    for policy in (
        RetentionPolicy(),
        RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=0),
        RetentionPolicy(daily=10, min_latest=1),
    ):
        plan = plan_retention(arts, policy)
        assert not any(a.pinned for a in plan.prune)
        assert {a.name for a in arts if a.pinned} <= names(plan.keep)


def test_negative_policy_values_rejected():
    with pytest.raises(ValueError):
        RetentionPolicy(daily=-1)
    with pytest.raises(ValueError):
        RetentionPolicy(min_latest=-1)


def test_duplicate_names_rejected():
    arts = [Artifact("same", ts(2024, 1, 1), 1), Artifact("same", ts(2024, 1, 2), 1)]
    with pytest.raises(ValueError, match="duplicate"):
        plan_retention(arts, RetentionPolicy())


# --- C3: byte reclamation -----------------------------------------------------

def test_reclaimed_bytes_sums_only_pruned_artifacts():
    arts = [
        Artifact("keep_new", ts(2024, 1, 3), 1000),
        Artifact("prune_a", ts(2024, 1, 2), 250),
        Artifact("prune_b", ts(2024, 1, 1), 125),
        Artifact("pinned_old", ts(2023, 1, 1), 9999, pinned=True),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert names(plan.prune) == {"prune_a", "prune_b"}
    assert plan.reclaimed_bytes == 375


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [Artifact("only", ts(2024, 1, 1), 42)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 0


def test_keep_and_prune_partition_all_inputs_and_bytes_add_up():
    arts = [Artifact(f"b{i}", ts(2024, 2, 1 + i), (i + 1) * 10) for i in range(10)]
    plan = plan_retention(arts, RetentionPolicy(daily=3, min_latest=1))
    assert names(plan.keep) | names(plan.prune) == names(arts)
    assert names(plan.keep) & names(plan.prune) == set()
    total = sum(a.size_bytes for a in arts)
    kept = sum(a.size_bytes for a in plan.keep)
    assert plan.reclaimed_bytes == total - kept


def test_plan_is_a_retention_plan_and_sorted_newest_first():
    arts = [Artifact("x", ts(2024, 1, 1), 1), Artifact("y", ts(2024, 1, 5), 1)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert isinstance(plan, RetentionPlan)
    assert [a.name for a in plan.keep] == ["y"]
    assert [a.name for a in plan.prune] == ["x"]
