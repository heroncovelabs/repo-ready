from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d27o9a_104 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)  # Friday


def art(name, ts, size=10, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


ZERO = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=0)


# C1: GFS classification by granularity -------------------------------------

def test_hourly_keeps_newest_per_hour_for_n_hours():
    arts = [art(f"h{i}", BASE - timedelta(hours=i, minutes=5)) for i in range(4)]
    arts.append(art("h0-late", BASE - timedelta(minutes=1)))  # 11:59, same UTC hour as h0 (11:55)
    policy = RetentionPolicy(hourly=2, daily=0, weekly=0, monthly=0, min_latest=0)
    plan = plan_retention(arts, policy)
    assert names(plan.keep) == {"h0-late", "h1"}
    assert plan.reasons["h1"] == ("hourly",)


def test_daily_keeps_newest_per_day():
    arts = [
        art("d0-am", datetime(2024, 3, 15, 1, tzinfo=UTC)),
        art("d0-pm", datetime(2024, 3, 15, 22, tzinfo=UTC)),
        art("d1", datetime(2024, 3, 14, 9, tzinfo=UTC)),
        art("d2", datetime(2024, 3, 13, 9, tzinfo=UTC)),
    ]
    policy = RetentionPolicy(hourly=0, daily=2, weekly=0, monthly=0, min_latest=0)
    plan = plan_retention(arts, policy)
    assert names(plan.keep) == {"d0-pm", "d1"}
    assert names(plan.prune) == {"d0-am", "d2"}


def test_weekly_uses_iso_weeks_starting_monday():
    # 2024-03-10 is Sunday (ISO week 10), 2024-03-11 is Monday (ISO week 11).
    arts = [
        art("w11-mon", datetime(2024, 3, 11, 0, 30, tzinfo=UTC)),
        art("w10-sun", datetime(2024, 3, 10, 23, 30, tzinfo=UTC)),
        art("w10-early", datetime(2024, 3, 4, 8, tzinfo=UTC)),
    ]
    policy = RetentionPolicy(hourly=0, daily=0, weekly=2, monthly=0, min_latest=0)
    plan = plan_retention(arts, policy)
    assert names(plan.keep) == {"w11-mon", "w10-sun"}
    assert names(plan.prune) == {"w10-early"}


def test_monthly_keeps_newest_per_calendar_month():
    arts = [
        art("jan-late", datetime(2024, 1, 31, 23, tzinfo=UTC)),
        art("feb", datetime(2024, 2, 15, tzinfo=UTC)),
        art("jan-early", datetime(2024, 1, 1, 0, 1, tzinfo=UTC)),
    ]
    policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=2, min_latest=0)
    plan = plan_retention(arts, policy)
    assert names(plan.keep) == {"feb", "jan-late"}
    assert names(plan.prune) == {"jan-early"}


def test_granularities_combine_and_reasons_accumulate():
    arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
    policy = RetentionPolicy(hourly=0, daily=2, weekly=0, monthly=0, min_latest=0)
    plan = plan_retention(arts, policy)
    assert names(plan.keep) == {"a0", "a1"}
    # a0 is kept by daily only; retention is union over rules
    assert plan.reasons["a0"] == ("daily",)


def test_keep_and_prune_partition_all_artifacts():
    arts = [art(f"a{i}", BASE - timedelta(hours=7 * i)) for i in range(20)]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1, min_latest=1))
    assert names(plan.keep) | names(plan.prune) == names(arts)
    assert names(plan.keep) & names(plan.prune) == set()


# C4: timezone-aware UTC timestamps -----------------------------------------

def test_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact(name="x", created_at=datetime(2024, 1, 1), size_bytes=1)


def test_non_utc_timestamps_are_normalised_to_utc_buckets():
    plus_two = timezone(timedelta(hours=2))
    # 2024-03-15 01:00 at UTC+2 is 2024-03-14 23:00 UTC -> UTC day 14.
    local = art("local", datetime(2024, 3, 15, 1, tzinfo=plus_two))
    utc_day14 = art("utc14", datetime(2024, 3, 14, 12, tzinfo=UTC))
    policy = RetentionPolicy(hourly=0, daily=1, weekly=0, monthly=0, min_latest=0)
    plan = plan_retention([local, utc_day14], policy)
    # Both fall in UTC day 14; the newer one (local, 23:00 UTC) wins.
    assert names(plan.keep) == {"local"}
    assert names(plan.prune) == {"utc14"}


def test_negative_offset_timestamp_bucketed_in_utc():
    minus_five = timezone(timedelta(hours=-5))
    # 2024-03-15 22:00 at UTC-5 is 2024-03-16 03:00 UTC -> UTC day 16.
    a = art("late-local", datetime(2024, 3, 15, 22, tzinfo=minus_five))
    b = art("utc15", datetime(2024, 3, 15, 23, tzinfo=UTC))
    policy = RetentionPolicy(hourly=0, daily=2, weekly=0, monthly=0, min_latest=0)
    plan = plan_retention([a, b], policy)
    assert names(plan.keep) == {"late-local", "utc15"}
    assert plan.keep[0].name == "late-local"


# Bucket boundaries ----------------------------------------------------------

def test_hour_boundary_is_exclusive_at_next_hour():
    a = art("h10-59", datetime(2024, 3, 15, 10, 59, 59, tzinfo=UTC))
    b = art("h11-00", datetime(2024, 3, 15, 11, 0, 0, tzinfo=UTC))
    policy = RetentionPolicy(hourly=2, daily=0, weekly=0, monthly=0, min_latest=0)
    plan = plan_retention([a, b], policy)
    assert names(plan.keep) == {"h10-59", "h11-00"}
    assert names(plan.prune) == set()
    policy1 = RetentionPolicy(hourly=1, daily=0, weekly=0, monthly=0, min_latest=0)
    assert names(plan_retention([a, b], policy1).keep) == {"h11-00"}


def test_day_boundary_midnight_utc():
    a = art("d14-2359", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC))
    b = art("d15-0000", datetime(2024, 3, 15, 0, 0, 0, tzinfo=UTC))
    policy = RetentionPolicy(hourly=0, daily=1, weekly=0, monthly=0, min_latest=0)
    assert names(plan_retention([a, b], policy).keep) == {"d15-0000"}


def test_month_boundary_end_of_february_leap_year():
    a = art("feb29", datetime(2024, 2, 29, 23, 59, tzinfo=UTC))
    b = art("mar1", datetime(2024, 3, 1, 0, 0, tzinfo=UTC))
    policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=2, min_latest=0)
    assert names(plan_retention([a, b], policy).keep) == {"feb29", "mar1"}
    policy1 = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=1, min_latest=0)
    assert names(plan_retention([a, b], policy1).keep) == {"mar1"}


def test_year_boundary_iso_week_53_2020():
    # 2020-12-31 is in ISO week 53 of 2020; 2021-01-01 is also ISO 2020-W53.
    a = art("w53-a", datetime(2020, 12, 28, 10, tzinfo=UTC))
    b = art("w53-b", datetime(2021, 1, 1, 10, tzinfo=UTC))
    policy = RetentionPolicy(hourly=0, daily=0, weekly=1, monthly=0, min_latest=0)
    assert names(plan_retention([a, b], policy).keep) == {"w53-b"}


# C2: pinned overrides and latest-N floor -------------------------------------

def test_pinned_artifact_kept_with_zero_counts():
    old = art("old-pinned", BASE - timedelta(days=400), pinned=True)
    new = art("new", BASE)
    plan = plan_retention([old, new], ZERO)
    assert "old-pinned" in names(plan.keep)
    assert plan.reasons["old-pinned"] == ("pinned",)


def test_pinned_does_not_consume_bucket_slots():
    pinned = art("pin", datetime(2024, 3, 15, 5, tzinfo=UTC), pinned=True)
    newer = art("newer", datetime(2024, 3, 15, 9, tzinfo=UTC))
    older = art("older", datetime(2024, 3, 15, 2, tzinfo=UTC))
    policy = RetentionPolicy(hourly=0, daily=1, weekly=0, monthly=0, min_latest=0)
    plan = plan_retention([pinned, newer, older], policy)
    assert names(plan.keep) == {"pin", "newer"}
    assert names(plan.prune) == {"older"}


def test_latest_n_floor_kept_with_zero_counts():
    arts = [art(f"a{i}", BASE - timedelta(days=i * 100)) for i in range(5)]
    policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=3)
    plan = plan_retention(arts, policy)
    assert names(plan.keep) == {"a0", "a1", "a2"}
    assert plan.reasons["a0"] == ("latest",)


def test_latest_floor_counts_pinned_newest_in_order():
    newest_pinned = art("np", BASE + timedelta(days=1), pinned=True)
    arts = [newest_pinned, art("x", BASE), art("y", BASE - timedelta(days=1))]
    policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=2)
    plan = plan_retention(arts, policy)
    assert names(plan.keep) == {"np", "x"}
    assert names(plan.prune) == {"y"}


def test_no_pinned_or_protected_artifact_is_pruned_under_zero_policy():
    arts = [
        art("p1", BASE - timedelta(days=9), pinned=True),
        art("l1", BASE),
        art("l2", BASE - timedelta(days=1)),
        art("gone", BASE - timedelta(days=2)),
        art("gone2", BASE - timedelta(days=3)),
    ]
    policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=2)
    plan = plan_retention(arts, policy)
    pruned = names(plan.prune)
    assert "p1" not in pruned
    assert {"l1", "l2"}.isdisjoint(pruned)
    assert pruned == {"gone", "gone2"}


def test_negative_policy_values_rejected():
    with pytest.raises(ValueError):
        RetentionPolicy(daily=-1)
    with pytest.raises(ValueError):
        RetentionPolicy(min_latest=-1)


def test_duplicate_names_rejected():
    with pytest.raises(ValueError, match="unique"):
        plan_retention([art("dup", BASE), art("dup", BASE)], ZERO)


# C3: byte reclamation -------------------------------------------------------

def test_reclaimed_bytes_sums_pruned_sizes_only():
    arts = [
        art("keep", BASE, size=1000),
        art("p", BASE - timedelta(days=50), size=250, pinned=True),
        art("old1", BASE - timedelta(days=60), size=300),
        art("old2", BASE - timedelta(days=70), size=450),
    ]
    policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=1)
    plan = plan_retention(arts, policy)
    assert plan.reclaimed_bytes == 750
    assert names(plan.prune) == {"old1", "old2"}


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("only", BASE, size=999)]
    policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=1)
    assert plan_retention(arts, policy).reclaimed_bytes == 0


def test_zero_size_artifacts_reclaim_nothing_and_negative_size_rejected():
    policy = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=1)
    plan = plan_retention([art("a", BASE), art("b", BASE - timedelta(days=9), size=0)], policy)
    assert names(plan.prune) == {"b"}
    assert plan.reclaimed_bytes == 0
    with pytest.raises(ValueError):
        Artifact(name="bad", created_at=BASE, size_bytes=-1)


def test_pruned_artifacts_are_never_pinned_or_latest():
    arts = [art(f"a{i}", BASE - timedelta(hours=i * 3), pinned=(i % 4 == 0)) for i in range(30)]
    plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=2))
    pruned = names(plan.prune)
    assert all(not a.pinned for a in arts if a.name in pruned)
    assert {"a0", "a1"}.isdisjoint(pruned)
