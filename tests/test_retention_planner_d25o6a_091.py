from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d25o6a_091 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=0, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


# --- C1: bucket classification -------------------------------------------

def test_hourly_keeps_newest_per_hour():
    arts = [
        art("a", BASE),
        art("b", BASE + timedelta(minutes=10)),  # same hour as "a", newer
        art("c", BASE - timedelta(hours=1)),
        art("d", BASE - timedelta(hours=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2))
    assert names(plan.keep) == {"b", "c"}
    assert names(plan.prune) == {"a", "d"}


def test_daily_keeps_newest_per_utc_day():
    arts = [
        art("d0", datetime(2024, 3, 15, 1, tzinfo=UTC)),
        art("d0b", datetime(2024, 3, 15, 23, tzinfo=UTC)),
        art("d1", datetime(2024, 3, 14, 5, tzinfo=UTC)),
        art("d2", datetime(2024, 3, 13, 5, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2))
    assert names(plan.keep) == {"d0b", "d1"}


def test_weekly_uses_iso_weeks():
    # 2024-03-10 (Sunday) belongs to ISO week 10; 2024-03-11 (Monday) to week 11.
    arts = [
        art("mon_w11", datetime(2024, 3, 11, 0, 30, tzinfo=UTC)),
        art("sun_w10", datetime(2024, 3, 10, 23, 30, tzinfo=UTC)),
        art("sun_w10_early", datetime(2024, 3, 10, 1, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2))
    assert names(plan.keep) == {"mon_w11", "sun_w10"}


def test_monthly_keeps_newest_per_month_across_year_boundary():
    arts = [
        art("dec_late", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
        art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
        art("dec_early", datetime(2023, 12, 1, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2))
    assert names(plan.keep) == {"dec_late", "jan"}
    assert names(plan.prune) == {"dec_early"}


def test_counts_combine_as_union():
    arts = [art(f"h{i}", BASE - timedelta(hours=i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=1))
    # hourly keeps h0,h1; daily keeps newest of the day (h0).
    assert names(plan.keep) == {"h0", "h1"}


def test_zero_counts_prune_everything_unprotected():
    arts = [art("x", BASE), art("y", BASE - timedelta(days=1))]
    plan = plan_retention(arts, RetentionPolicy())
    assert plan.keep == ()
    assert names(plan.prune) == {"x", "y"}


# --- C2: pins and latest-N floor -----------------------------------------

def test_min_latest_floor_survives_zero_counts():
    arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=2))
    assert names(plan.keep) == {"a0", "a1"}
    assert plan.protected == frozenset({"a0", "a1"})


def test_pinned_artifact_kept_with_zero_counts():
    arts = [art("old", BASE - timedelta(days=400), pinned=True), art("new", BASE)]
    plan = plan_retention(arts, RetentionPolicy())
    assert names(plan.keep) == {"old"}
    assert names(plan.prune) == {"new"}


def test_pinned_overrides_bucket_rules_and_is_protected():
    arts = [art("p", BASE - timedelta(days=30), pinned=True), art("q", BASE)]
    plan = plan_retention(arts, RetentionPolicy(daily=1))
    assert "p" in names(plan.keep)
    assert "p" in plan.protected
    assert "p" not in names(plan.prune)


def test_pinned_newest_does_not_shift_bucket_choice():
    arts = [art("pin", BASE - timedelta(hours=1), pinned=True), art("n", BASE)]
    plan = plan_retention(arts, RetentionPolicy(hourly=1))
    assert names(plan.keep) == {"pin", "n"}


# --- C3: reclaimed bytes and safety --------------------------------------

def test_reclaimed_bytes_sums_pruned_sizes_only():
    arts = [
        art("keep", BASE, size=100),
        art("gone1", BASE - timedelta(days=5), size=250),
        art("gone2", BASE - timedelta(days=6), size=50),
        art("pinned", BASE - timedelta(days=9), size=10_000, pinned=True),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert names(plan.prune) == {"gone1", "gone2"}
    assert plan.reclaimed_bytes == 300


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("a", BASE, size=42)]
    plan = plan_retention(arts, RetentionPolicy(daily=1))
    assert plan.reclaimed_bytes == 0
    assert plan.prune == ()


def test_no_pinned_or_protected_artifact_is_ever_pruned():
    arts = [art(f"v{i}", BASE - timedelta(hours=i * 7), size=1, pinned=(i % 4 == 0)) for i in range(30)]
    plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=2))
    pruned = names(plan.prune)
    assert not (pruned & plan.protected)
    assert not any(a.pinned for a in plan.prune)
    assert names(plan.keep) | pruned == names(arts)
    assert names(plan.keep) & pruned == set()


def test_verify_plan_rejects_pinned_in_prune():
    pinned = art("p", BASE, pinned=True)
    bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
    with pytest.raises(RetentionSafetyError):
        verify_plan(bad)


def test_verify_plan_rejects_protected_in_prune():
    a = art("a", BASE)
    bad = RetentionPlan(keep=(), prune=(a,), protected=frozenset({"a"}))
    with pytest.raises(RetentionSafetyError):
        verify_plan(bad)


def test_verify_plan_accepts_valid_plan():
    a = art("a", BASE)
    verify_plan(RetentionPlan(keep=(a,), prune=(), protected=frozenset({"a"})))


# --- C4: timestamps, boundaries, validation -------------------------------

def test_naive_timestamp_rejected():
    with pytest.raises(ValueError):
        art("n", datetime(2024, 1, 1))


def test_non_utc_offset_normalised_to_utc_for_bucketing():
    plus2 = timezone(timedelta(hours=2))
    # 2024-03-15 01:30 at +02:00 is 2024-03-14 23:30 UTC -> UTC day 14.
    a = art("local", datetime(2024, 3, 15, 1, 30, tzinfo=plus2))
    b = art("utc_day15", datetime(2024, 3, 15, 0, 10, tzinfo=UTC))
    plan = plan_retention([a, b], RetentionPolicy(daily=2))
    assert names(plan.keep) == {"local", "utc_day15"}
    plan = plan_retention([a, b], RetentionPolicy(daily=1))
    assert names(plan.keep) == {"utc_day15"}


def test_bucket_boundary_is_exclusive_at_next_hour():
    at_boundary = art("next", datetime(2024, 3, 15, 13, 0, tzinfo=UTC))
    before = art("prev", datetime(2024, 3, 15, 12, 59, 59, tzinfo=UTC))
    plan = plan_retention([before, at_boundary], RetentionPolicy(hourly=2))
    assert names(plan.keep) == {"prev", "next"}
    plan = plan_retention([before, at_boundary], RetentionPolicy(hourly=1))
    assert names(plan.keep) == {"next"}


def test_day_boundary_uses_utc_midnight():
    midnight = art("d15", datetime(2024, 3, 15, 0, 0, tzinfo=UTC))
    prev = art("d14", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC))
    plan = plan_retention([prev, midnight], RetentionPolicy(daily=1))
    assert names(plan.keep) == {"d15"}


def test_duplicate_names_rejected():
    with pytest.raises(ValueError):
        plan_retention([art("x", BASE), art("x", BASE)], RetentionPolicy())


@pytest.mark.parametrize("field", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_negative_policy_counts_rejected(field):
    with pytest.raises(ValueError):
        RetentionPolicy(**{field: -1})


def test_negative_size_rejected():
    with pytest.raises(ValueError):
        art("s", BASE, size=-1)


def test_empty_input_yields_empty_plan():
    plan = plan_retention([], RetentionPolicy(daily=3, min_latest=2))
    assert plan.keep == () and plan.prune == () and plan.reclaimed_bytes == 0
