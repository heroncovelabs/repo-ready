from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d25o4_140 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, ts, size=0, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts):
    return {a.name for a in artifacts}


# --- C1: classification by hourly / daily / weekly / monthly counts -------------


def test_hourly_keeps_newest_per_hour_for_recent_hours():
    base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
    items = [
        art("h12a", base),
        art("h12b", base + timedelta(minutes=30)),  # newest in 12:xx bucket
        art("h11", base - timedelta(hours=1)),
        art("h10", base - timedelta(hours=2)),
    ]
    plan = plan_retention(items, RetentionPolicy(hourly=2))
    assert names(plan.keep) == {"h12b", "h11"}
    assert names(plan.prune) == {"h12a", "h10"}


def test_daily_keeps_newest_per_day():
    items = [
        art("d3a", datetime(2024, 3, 3, 8, tzinfo=UTC)),
        art("d3b", datetime(2024, 3, 3, 20, tzinfo=UTC)),
        art("d2", datetime(2024, 3, 2, 9, tzinfo=UTC)),
        art("d1", datetime(2024, 3, 1, 9, tzinfo=UTC)),
    ]
    plan = plan_retention(items, RetentionPolicy(daily=2))
    assert names(plan.keep) == {"d3b", "d2"}


def test_weekly_keeps_newest_per_iso_week():
    items = [
        art("w2a", datetime(2024, 3, 11, 1, tzinfo=UTC)),  # Monday, ISO week 11
        art("w2b", datetime(2024, 3, 17, 23, tzinfo=UTC)),  # Sunday, ISO week 11
        art("w1", datetime(2024, 3, 10, 12, tzinfo=UTC)),  # ISO week 10
        art("w0", datetime(2024, 3, 3, 12, tzinfo=UTC)),  # ISO week 9
    ]
    plan = plan_retention(items, RetentionPolicy(weekly=2))
    assert names(plan.keep) == {"w2b", "w1"}


def test_monthly_keeps_newest_per_calendar_month():
    items = [
        art("m3a", datetime(2024, 3, 1, tzinfo=UTC)),
        art("m3b", datetime(2024, 3, 31, 23, 59, tzinfo=UTC)),
        art("m2", datetime(2024, 2, 15, tzinfo=UTC)),
        art("m1", datetime(2024, 1, 15, tzinfo=UTC)),
    ]
    plan = plan_retention(items, RetentionPolicy(monthly=2))
    assert names(plan.keep) == {"m3b", "m2"}


def test_tiers_combine_as_union():
    base = datetime(2024, 3, 10, 12, tzinfo=UTC)
    items = [art(f"a{i}", base - timedelta(days=i)) for i in range(40)]
    plan = plan_retention(items, RetentionPolicy(daily=3, monthly=2))
    # daily=3 keeps a0..a2 (Mar 10, 9, 8); monthly=2 keeps newest of March (a0)
    # and newest of February (a10 = Feb 29). Union is {a0, a1, a2, a10}.
    assert names(plan.keep) == {"a0", "a1", "a2", "a10"}


# --- C2: pinned and latest-N floor survive zero counts --------------------------


def test_zero_counts_with_latest_n_floor_keeps_newest_n():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    items = [art(f"x{i}", base + timedelta(days=i), size=10) for i in range(5)]
    plan = plan_retention(items, RetentionPolicy(latest_n=2))
    assert names(plan.keep) == {"x4", "x3"}
    assert names(plan.prune) == {"x0", "x1", "x2"}


def test_zero_counts_and_no_floor_prunes_everything_unpinned():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    items = [art(f"x{i}", base + timedelta(days=i)) for i in range(3)]
    plan = plan_retention(items, RetentionPolicy())
    assert plan.keep == ()
    assert names(plan.prune) == {"x0", "x1", "x2"}


def test_pinned_artifact_kept_with_zero_counts():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    items = [
        art("old_pinned", base, size=7, pinned=True),
        art("old", base + timedelta(days=1), size=5),
        art("new", base + timedelta(days=2), size=3),
    ]
    plan = plan_retention(items, RetentionPolicy(latest_n=1))
    assert "old_pinned" in names(plan.keep)
    assert "old_pinned" not in names(plan.prune)
    assert names(plan.prune) == {"old"}


def test_pinned_artifact_overrides_bucket_pruning():
    base = datetime(2024, 1, 1, 9, tzinfo=UTC)
    items = [
        art("same_hour_old", base, pinned=True),
        art("same_hour_new", base + timedelta(minutes=5)),
    ]
    plan = plan_retention(items, RetentionPolicy(hourly=1))
    assert names(plan.keep) == {"same_hour_old", "same_hour_new"}
    assert plan.prune == ()


def test_latest_n_floor_protects_even_when_tiers_would_prune():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    items = [art(f"d{i}", base + timedelta(days=i)) for i in range(4)]
    plan = plan_retention(items, RetentionPolicy(daily=1, latest_n=3))
    assert {"d3", "d2", "d1"} <= names(plan.keep)
    assert "d0" in names(plan.prune)


# --- C3: reclaimed bytes and protection invariant -------------------------------


def test_reclaimed_bytes_sums_only_pruned_sizes():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    items = [
        art("p", base, size=1000, pinned=True),
        art("a", base + timedelta(days=1), size=200),
        art("b", base + timedelta(days=2), size=30),
        art("c", base + timedelta(days=3), size=4),
    ]
    plan = plan_retention(items, RetentionPolicy(latest_n=1))
    assert names(plan.prune) == {"a", "b"}
    assert plan.reclaimed_bytes == 230
    assert plan.kept_bytes == 1004


def test_reclaimed_bytes_zero_when_nothing_pruned():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    items = [art("a", base, size=50)]
    plan = plan_retention(items, RetentionPolicy(latest_n=1))
    assert plan.reclaimed_bytes == 0


def test_pinned_and_protected_never_marked_for_deletion():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    items = [
        art(f"n{i}", base + timedelta(hours=i), size=i, pinned=(i % 3 == 0))
        for i in range(30)
    ]
    policy = RetentionPolicy(hourly=2, daily=1, weekly=1, monthly=1, latest_n=4)
    plan = plan_retention(items, policy)
    pinned = {a.name for a in items if a.pinned}
    floor = {a.name for a in sorted(items, key=lambda a: a.created_at)[-4:]}
    assert not (names(plan.prune) & pinned)
    assert not (names(plan.prune) & floor)
    assert names(plan.protected) == pinned | floor
    assert names(plan.keep) | names(plan.prune) == names(items)


def test_invalid_size_rejected():
    with pytest.raises(ValueError):
        art("bad", datetime(2024, 1, 1, tzinfo=UTC), size=-1)


# --- C4: UTC awareness, bucket boundaries, validation ---------------------------


def test_naive_timestamp_rejected():
    with pytest.raises(ValueError):
        art("naive", datetime(2024, 1, 1))


def test_non_utc_offset_normalised_to_utc_buckets():
    # 2024-03-10 23:30 at UTC-05:00 is 2024-03-11 04:30 UTC: a different UTC day.
    est = timezone(timedelta(hours=-5))
    items = [
        art("est_late", datetime(2024, 3, 10, 23, 30, tzinfo=est)),
        art("utc_early", datetime(2024, 3, 11, 1, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(items, RetentionPolicy(daily=2))
    # Both fall on UTC 2024-03-11, so only the newest (04:30 UTC) is kept.
    assert names(plan.keep) == {"est_late"}
    assert names(plan.prune) == {"utc_early"}


def test_day_boundary_is_utc_midnight():
    items = [
        art("before_midnight", datetime(2024, 3, 10, 23, 59, 59, tzinfo=UTC)),
        art("after_midnight", datetime(2024, 3, 11, 0, 0, 1, tzinfo=UTC)),
    ]
    plan = plan_retention(items, RetentionPolicy(daily=2))
    assert names(plan.keep) == {"before_midnight", "after_midnight"}
    plan_one = plan_retention(items, RetentionPolicy(daily=1))
    assert names(plan_one.keep) == {"after_midnight"}


def test_iso_week_boundary_sunday_vs_monday():
    items = [
        art("sun", datetime(2024, 3, 10, 23, 59, tzinfo=UTC)),  # ISO week 10
        art("mon", datetime(2024, 3, 11, 0, 0, tzinfo=UTC)),  # ISO week 11
    ]
    plan = plan_retention(items, RetentionPolicy(weekly=1))
    assert names(plan.keep) == {"mon"}
    plan = plan_retention(items, RetentionPolicy(weekly=2))
    assert names(plan.keep) == {"sun", "mon"}


def test_month_boundary_end_of_february_vs_march():
    items = [
        art("feb29", datetime(2024, 2, 29, 23, 0, tzinfo=UTC)),
        art("mar1", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(items, RetentionPolicy(monthly=1))
    assert names(plan.keep) == {"mar1"}
    plan = plan_retention(items, RetentionPolicy(monthly=2))
    assert names(plan.keep) == {"feb29", "mar1"}


def test_hour_boundary_top_of_hour():
    items = [
        art("h10_59", datetime(2024, 3, 10, 10, 59, tzinfo=UTC)),
        art("h11_00", datetime(2024, 3, 10, 11, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(items, RetentionPolicy(hourly=1))
    assert names(plan.keep) == {"h11_00"}


def test_duplicate_names_rejected():
    ts = datetime(2024, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError):
        plan_retention([art("a", ts), art("a", ts)], RetentionPolicy())


@pytest.mark.parametrize("field", ["hourly", "daily", "weekly", "monthly", "latest_n"])
def test_negative_policy_counts_rejected(field):
    with pytest.raises(ValueError):
        RetentionPolicy(**{field: -1})
