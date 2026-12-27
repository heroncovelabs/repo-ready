from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d27o10c_041 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 10) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size)


def names(items) -> set[str]:
    return {a.name for a in items}


# --- C1: classification by granularity -------------------------------------

def test_hourly_keeps_newest_per_recent_hour():
    base = datetime(2024, 5, 1, 12, 0, tzinfo=UTC)
    arts = [
        art("a", base),  # 12:00
        art("b", base + timedelta(minutes=30)),  # 12:30 -> newest of hour 12
        art("c", base - timedelta(hours=1)),  # 11:00
        art("d", base - timedelta(hours=2)),  # 10:00
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"b", "c"}
    assert names(plan.prune) == {"a", "d"}


def test_daily_keeps_newest_per_day():
    base = datetime(2024, 5, 10, 8, 0, tzinfo=UTC)
    arts = [
        art("d10", base),
        art("d10b", base + timedelta(hours=10)),
        art("d9", base - timedelta(days=1)),
        art("d8", base - timedelta(days=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"d10b", "d9"}


def test_weekly_uses_iso_weeks_starting_monday():
    # 2024-05-05 is a Sunday (ISO week 18), 2024-05-06 is Monday (week 19).
    arts = [
        art("sun", datetime(2024, 5, 5, 23, 0, tzinfo=UTC)),
        art("mon", datetime(2024, 5, 6, 1, 0, tzinfo=UTC)),
        art("prev_fri", datetime(2024, 4, 26, 9, 0, tzinfo=UTC)),
    ]
    # Week 19 newest is "mon"; week 18 newest is "sun"; week 17 is "prev_fri".
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"mon", "sun"}
    plan = plan_retention(arts, RetentionPolicy(weekly=3, min_latest=0))
    assert names(plan.keep) == {"mon", "sun", "prev_fri"}


def test_monthly_keeps_newest_per_month():
    arts = [
        art("jun1", datetime(2024, 6, 1, 0, 0, tzinfo=UTC)),
        art("jun30", datetime(2024, 6, 30, 23, 0, tzinfo=UTC)),
        art("may", datetime(2024, 5, 31, 23, 59, tzinfo=UTC)),
        art("apr", datetime(2024, 4, 15, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"jun30", "may"}


def test_counts_combine_across_granularities():
    base = datetime(2024, 5, 10, 8, 0, tzinfo=UTC)
    arts = [art(f"h{i}", base - timedelta(hours=i)) for i in range(6)]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=1, min_latest=0))
    # hourly keeps h0, h1; daily keeps newest of the day, which is h0.
    assert names(plan.keep) == {"h0", "h1"}
    assert plan.reasons["h0"] == ("hourly", "daily")


def test_zero_counts_prune_everything_except_floor():
    base = datetime(2024, 5, 10, tzinfo=UTC)
    arts = [art(f"a{i}", base - timedelta(days=i)) for i in range(4)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert names(plan.prune) == {f"a{i}" for i in range(4)}


# --- timezone handling -------------------------------------------------------

def test_offset_timestamps_are_normalised_to_utc_for_bucketing():
    # 2024-05-01 01:00 at UTC+05:00 is 2024-04-30 20:00 UTC -> April bucket.
    plus5 = timezone(timedelta(hours=5))
    arts = [
        art("apr_local", datetime(2024, 5, 1, 1, 0, tzinfo=plus5)),
        art("apr_late", datetime(2024, 4, 30, 23, 0, tzinfo=UTC)),
        art("mar", datetime(2024, 3, 31, 12, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    # newest in April is apr_late (23:00 UTC) vs apr_local (20:00 UTC).
    assert names(plan.keep) == {"apr_late", "mar"}


def test_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact("x", datetime(2024, 1, 1), 1)


def test_negative_size_rejected():
    with pytest.raises(ValueError):
        Artifact("x", datetime(2024, 1, 1, tzinfo=UTC), -1)


def test_duplicate_names_rejected():
    t = datetime(2024, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="duplicate"):
        plan_retention([art("x", t), art("x", t)], RetentionPolicy())


# --- bucket boundaries -------------------------------------------------------

def test_hour_boundary_is_exclusive_at_next_hour():
    arts = [
        art("end_h12", datetime(2024, 5, 1, 12, 59, 59, 999999, tzinfo=UTC)),
        art("start_h13", datetime(2024, 5, 1, 13, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"end_h12", "start_h13"}
    plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
    assert names(plan.keep) == {"start_h13"}


def test_day_boundary_at_utc_midnight():
    arts = [
        art("prev_23", datetime(2024, 5, 1, 23, 59, tzinfo=UTC)),
        art("day_00", datetime(2024, 5, 2, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"prev_23", "day_00"}
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"day_00"}


def test_week_boundary_sunday_to_monday():
    arts = [
        art("sun_end", datetime(2024, 5, 5, 23, 59, 59, tzinfo=UTC)),
        art("mon_start", datetime(2024, 5, 6, 0, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert names(plan.keep) == {"mon_start"}


def test_year_boundary_for_monthly_and_iso_week():
    # 2024-12-31 is ISO week 2025-W01; 2025-01-01 is also W01 of 2025.
    arts = [
        art("dec31", datetime(2024, 12, 31, 12, 0, tzinfo=UTC)),
        art("jan1", datetime(2025, 1, 1, 12, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"jan1"}
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"dec31", "jan1"}


# --- C2: pinned overrides and safety floor ----------------------------------

def test_pinned_artifact_kept_even_with_zero_counts():
    base = datetime(2024, 5, 10, tzinfo=UTC)
    arts = [art("old", base - timedelta(days=100)), art("new", base)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0), pinned=["old"])
    assert names(plan.keep) == {"old"}
    assert names(plan.prune) == {"new"}
    assert plan.reasons["old"] == ("pinned",)


def test_pin_of_unknown_name_is_ignored():
    base = datetime(2024, 5, 10, tzinfo=UTC)
    plan = plan_retention([art("a", base)], RetentionPolicy(min_latest=0), pinned=["ghost"])
    assert names(plan.keep) == set()
    assert names(plan.prune) == {"a"}


def test_min_latest_floor_kept_with_zero_counts():
    base = datetime(2024, 5, 10, tzinfo=UTC)
    arts = [art(f"a{i}", base - timedelta(days=i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=2))
    assert names(plan.keep) == {"a0", "a1"}
    assert plan.reasons["a0"] == ("min_latest",)


def test_min_latest_floor_uses_timestamp_not_input_order():
    base = datetime(2024, 5, 10, tzinfo=UTC)
    arts = [art("old", base - timedelta(days=3)), art("new", base)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert names(plan.keep) == {"new"}


def test_protected_never_in_prune_even_with_aggressive_pins():
    base = datetime(2024, 5, 10, tzinfo=UTC)
    arts = [art(f"a{i}", base - timedelta(hours=i)) for i in range(10)]
    pins = {"a3", "a7"}
    plan = plan_retention(arts, RetentionPolicy(min_latest=2), pinned=pins)
    assert pins <= names(plan.keep)
    assert {"a0", "a1"} <= names(plan.keep)
    assert not (names(plan.prune) & (pins | {"a0", "a1"}))


def test_negative_policy_rejected():
    with pytest.raises(ValueError):
        RetentionPolicy(daily=-1)


# --- C3: byte reclamation ----------------------------------------------------

def test_reclaimed_bytes_sums_pruned_sizes_only():
    base = datetime(2024, 5, 10, tzinfo=UTC)
    arts = [
        art("keep_new", base, size=100),
        art("prune_a", base - timedelta(days=1), size=250),
        art("prune_b", base - timedelta(days=2), size=1000),
        art("pinned_old", base - timedelta(days=3), size=5000),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1), pinned=["pinned_old"])
    assert plan.reclaimed_bytes == 1250
    assert plan.kept_bytes == 5100
    assert plan.reclaimed_bytes + plan.kept_bytes == sum(a.size_bytes for a in arts)


def test_reclaimed_bytes_zero_when_nothing_pruned():
    base = datetime(2024, 5, 10, tzinfo=UTC)
    arts = [art("a", base, size=42)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 0
    assert plan.prune == ()


def test_empty_input_yields_empty_plan():
    plan = plan_retention([], RetentionPolicy())
    assert plan.keep == () and plan.prune == () and plan.reclaimed_bytes == 0


def test_output_is_deterministic_newest_first():
    base = datetime(2024, 5, 10, tzinfo=UTC)
    arts = [art("b", base), art("a", base), art("c", base - timedelta(days=1))]
    policy = RetentionPolicy(daily=2, min_latest=0)
    plan = plan_retention(arts, policy)
    # Equal timestamps tie-break on name (larger name is "newer"), so "b" wins the day.
    assert [a.name for a in plan.keep] == ["b", "c"]
    assert [a.name for a in plan.prune] == ["a"]
    again = plan_retention(list(reversed(arts)), policy)
    assert again == plan
