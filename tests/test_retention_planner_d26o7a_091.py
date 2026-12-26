from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7a_091 import (
    Artifact,
    RetentionPolicy,
    bucket_keys,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 30, tzinfo=UTC)  # Friday


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


# --- C4: timezone-aware UTC timestamps -------------------------------------

def test_naive_timestamp_is_rejected():
    with pytest.raises(ValueError):
        art("a", datetime(2024, 1, 1, 0, 0))


def test_non_utc_offset_is_normalised_to_utc():
    plus2 = timezone(timedelta(hours=2))
    a = art("a", datetime(2024, 3, 15, 14, 30, tzinfo=plus2))
    assert a.created_at == BASE
    assert a.created_at.utcoffset() == timedelta(0)


def test_bucket_uses_utc_not_local_date():
    # 23:30 at UTC-5 on the 14th is 04:30 UTC on the 15th.
    minus5 = timezone(timedelta(hours=-5))
    a = art("a", datetime(2024, 3, 14, 23, 30, tzinfo=minus5))
    assert bucket_keys(a.created_at)["daily"] == (2024, 3, 15)


def test_bucket_keys_reject_naive_datetime():
    with pytest.raises(ValueError):
        bucket_keys(datetime(2024, 3, 15))


# --- C1: GFS classification and bucket boundaries --------------------------

def test_hourly_keeps_newest_per_hour_for_n_hours():
    arts = [art(f"h{i}", BASE - timedelta(minutes=i * 20)) for i in range(6)]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    # Times: 12:30, 12:10, 11:50, 11:30, 11:10, 10:50. Newest per hour bucket
    # within the two most recent buckets: 12:xx -> h0, 11:xx -> h2.
    assert names(plan.keep) == {"h0", "h2"}


def test_hourly_bucket_boundary_at_hour_change():
    a = art("a", datetime(2024, 3, 15, 12, 59, 59, tzinfo=UTC))
    b = art("b", datetime(2024, 3, 15, 13, 0, 0, tzinfo=UTC))
    plan = plan_retention([a, b], RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"a", "b"}
    plan = plan_retention([a, b], RetentionPolicy(hourly=1, min_latest=0))
    assert names(plan.keep) == {"b"}


def test_daily_bucket_boundary_at_midnight_utc():
    before = art("before", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC))
    after = art("after", datetime(2024, 3, 15, 0, 0, 0, tzinfo=UTC))
    plan = plan_retention([before, after], RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"before", "after"}
    plan = plan_retention([before, after], RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"after"}


def test_weekly_bucket_boundary_is_iso_monday():
    # 2024-03-17 is Sunday (ISO week 11), 2024-03-18 is Monday (ISO week 12).
    sun = art("sun", datetime(2024, 3, 17, 23, 0, tzinfo=UTC))
    mon = art("mon", datetime(2024, 3, 18, 1, 0, tzinfo=UTC))
    assert bucket_keys(sun.created_at)["weekly"] != bucket_keys(mon.created_at)["weekly"]
    plan = plan_retention([sun, mon], RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"sun", "mon"}
    plan = plan_retention([sun, mon], RetentionPolicy(weekly=1, min_latest=0))
    assert names(plan.keep) == {"mon"}


def test_iso_week_across_year_boundary():
    # 2024-12-31 belongs to ISO week 1 of 2025.
    key = bucket_keys(datetime(2024, 12, 31, 10, tzinfo=UTC))["weekly"]
    assert key == (2025, 1)


def test_monthly_bucket_boundary_at_month_end():
    jan = art("jan", datetime(2024, 1, 31, 23, 59, tzinfo=UTC))
    feb = art("feb", datetime(2024, 2, 1, 0, 0, tzinfo=UTC))
    plan = plan_retention([jan, feb], RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"jan", "feb"}
    plan = plan_retention([jan, feb], RetentionPolicy(monthly=1, min_latest=0))
    assert names(plan.keep) == {"feb"}


def test_union_of_granularities_keeps_artifact_once():
    arts = [art(f"d{i}", BASE - timedelta(days=i)) for i in range(10)]
    plan = plan_retention(arts, RetentionPolicy(daily=3, min_latest=0))
    assert names(plan.keep) == {"d0", "d1", "d2"}
    assert len(plan.keep) + len(plan.prune) == len(arts)


def test_only_newest_artifact_per_bucket_is_kept_for_that_bucket():
    early = art("early", datetime(2024, 3, 15, 1, 0, tzinfo=UTC))
    late = art("late", datetime(2024, 3, 15, 22, 0, tzinfo=UTC))
    plan = plan_retention([early, late], RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"late"}
    assert names(plan.prune) == {"early"}


# --- C2: pinned overrides and latest-N floor -------------------------------

def test_pinned_artifact_survives_zero_retention():
    pinned = art("pin", BASE - timedelta(days=400), pinned=True)
    other = art("other", BASE - timedelta(days=401))
    plan = plan_retention(
        [pinned, other],
        RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_latest=0),
    )
    assert names(plan.keep) == {"pin"}
    assert names(plan.prune) == {"other"}
    assert plan.reasons["pin"] == ("pinned",)


def test_pinned_artifact_outside_all_buckets_is_kept():
    pinned = art("pin", BASE - timedelta(days=900), pinned=True)
    recent = [art(f"r{i}", BASE - timedelta(hours=i)) for i in range(3)]
    plan = plan_retention([pinned, *recent], RetentionPolicy(hourly=1, min_latest=0))
    assert "pin" in names(plan.keep)


def test_latest_n_floor_survives_zero_counts():
    arts = [art(f"a{i}", BASE - timedelta(days=i * 365)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=2))
    assert names(plan.keep) == {"a0", "a1"}
    assert plan.reasons["a0"] == ("latest",)


def test_latest_floor_default_keeps_single_newest():
    arts = [art("old", BASE - timedelta(days=30)), art("new", BASE)]
    plan = plan_retention(arts, RetentionPolicy())
    assert names(plan.keep) == {"new"}


def test_zero_min_latest_with_zero_counts_prunes_everything_unpinned():
    arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert names(plan.prune) == {"a", "b"}


def test_pinned_and_latest_both_reported_in_reasons():
    arts = [art("a", BASE, pinned=True), art("b", BASE - timedelta(days=1))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reasons["a"] == ("latest", "pinned")


def test_no_protected_artifact_is_ever_pruned():
    arts = [
        art(f"x{i}", BASE - timedelta(hours=i * 7), pinned=(i % 4 == 0))
        for i in range(60)
    ]
    policy = RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1, min_latest=3)
    plan = plan_retention(arts, policy)
    protected = {a.name for a in arts if a.pinned}
    protected |= {a.name for a in sorted(arts, key=lambda a: a.created_at)[-3:]}
    assert not (names(plan.prune) & protected)
    assert names(plan.keep) | names(plan.prune) == names(arts)


# --- C3: byte reclamation ---------------------------------------------------

def test_reclaimed_bytes_sums_pruned_sizes_only():
    keep_a = art("keep", BASE, size=1000)
    prune_a = art("p1", BASE - timedelta(days=10), size=250)
    prune_b = art("p2", BASE - timedelta(days=20), size=750)
    plan = plan_retention([keep_a, prune_a, prune_b], RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 1000
    assert names(plan.prune) == {"p1", "p2"}


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("a", BASE, size=500)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 0
    assert plan.prune == ()


def test_pinned_bytes_are_not_reclaimed():
    pinned = art("pin", BASE - timedelta(days=99), size=4096, pinned=True)
    old = art("old", BASE - timedelta(days=100), size=512)
    plan = plan_retention([pinned, art("new", BASE, size=1)], RetentionPolicy(min_latest=1))
    assert "pin" in names(plan.keep)
    assert plan.reclaimed_bytes == 0
    plan2 = plan_retention([pinned, old, art("new", BASE, size=1)], RetentionPolicy(min_latest=1))
    assert plan2.reclaimed_bytes == 512
    assert "pin" in names(plan2.keep)


def test_negative_size_rejected():
    with pytest.raises(ValueError):
        art("bad", BASE, size=-1)


def test_duplicate_names_rejected():
    with pytest.raises(ValueError):
        plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())


def test_negative_policy_count_rejected():
    with pytest.raises(ValueError):
        RetentionPolicy(daily=-1)
