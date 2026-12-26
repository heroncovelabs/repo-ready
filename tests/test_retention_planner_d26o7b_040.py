from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7b_040 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


def test_naive_datetime_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact("a", datetime(2024, 1, 1, 12, 0))


def test_aware_non_utc_normalised_to_utc():
    plus2 = timezone(timedelta(hours=2))
    a = art("a", datetime(2024, 1, 1, 14, 0, tzinfo=plus2))
    assert a.created_at == datetime(2024, 1, 1, 12, 0, tzinfo=UTC)
    assert a.created_at.utcoffset() == timedelta(0)


def test_bucket_day_boundary_uses_utc_not_local():
    plus2 = timezone(timedelta(hours=2))
    # 2024-01-02 01:00 at UTC+2 is 2024-01-01 23:00 UTC: same UTC day as 23:30 UTC.
    same_day_a = art("same-a", datetime(2024, 1, 2, 1, 0, tzinfo=plus2))
    same_day_b = art("same-b", datetime(2024, 1, 1, 23, 30, tzinfo=UTC))
    plan = plan_retention([same_day_a, same_day_b], RetentionPolicy(daily=1, latest_n=0))
    assert names(plan.keep) == {"same-b"}  # newest UTC instant wins within UTC day
    assert names(plan.prune) == {"same-a"}
    # 2024-01-02 00:30 UTC is a new UTC day, so daily=2 keeps it too.
    next_day = art("next", datetime(2024, 1, 2, 0, 30, tzinfo=UTC))
    plan2 = plan_retention([same_day_a, same_day_b, next_day], RetentionPolicy(daily=2, latest_n=0))
    assert names(plan2.keep) == {"next", "same-b"}


def test_hourly_bucket_boundary():
    base = datetime(2024, 3, 10, 5, 0, tzinfo=UTC)
    arts = [
        art("h5-00", base),
        art("h5-59", base + timedelta(minutes=59)),
        art("h6-00", base + timedelta(hours=1)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, latest_n=0))
    # Newest in hour 6 and newest in hour 5 are kept; older hour-5 copy pruned.
    assert names(plan.keep) == {"h6-00", "h5-59"}
    assert names(plan.prune) == {"h5-00"}


def test_daily_bucket_boundary_midnight():
    arts = [
        art("d1-2359", datetime(2024, 5, 1, 23, 59, 59, tzinfo=UTC)),
        art("d2-0000", datetime(2024, 5, 2, 0, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, latest_n=0))
    assert names(plan.keep) == {"d1-2359", "d2-0000"}


def test_weekly_bucket_iso_monday_boundary():
    # 2024-01-07 is a Sunday, 2024-01-08 is the Monday starting a new ISO week.
    arts = [
        art("sun", datetime(2024, 1, 7, 12, 0, tzinfo=UTC)),
        art("mon", datetime(2024, 1, 8, 0, 0, tzinfo=UTC)),
        art("mon-late", datetime(2024, 1, 8, 9, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, latest_n=0))
    assert names(plan.keep) == {"mon-late", "sun"}
    assert names(plan.prune) == {"mon"}


def test_monthly_bucket_boundary_and_year_rollover():
    arts = [
        art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
        art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, latest_n=0))
    assert names(plan.keep) == {"dec", "jan"}
    plan1 = plan_retention(arts, RetentionPolicy(monthly=1, latest_n=0))
    assert names(plan1.keep) == {"jan"}


def test_counts_limit_number_of_buckets():
    base = datetime(2024, 6, 1, 0, 0, tzinfo=UTC)
    arts = [art(f"d{i}", base + timedelta(days=i)) for i in range(10)]
    plan = plan_retention(arts, RetentionPolicy(daily=3, latest_n=0))
    assert names(plan.keep) == {"d9", "d8", "d7"}
    assert len(plan.prune) == 7


def test_zero_counts_with_default_floor_keep_only_latest():
    base = datetime(2024, 6, 1, tzinfo=UTC)
    arts = [art(f"a{i}", base + timedelta(hours=i)) for i in range(4)]
    plan = plan_retention(arts, RetentionPolicy())
    assert names(plan.keep) == {"a3"}
    assert names(plan.protected) == {"a3"}


def test_latest_n_floor_preserved_when_counts_zero():
    base = datetime(2024, 6, 1, tzinfo=UTC)
    arts = [art(f"a{i}", base + timedelta(days=i), size=5) for i in range(6)]
    plan = plan_retention(arts, RetentionPolicy(latest_n=3))
    assert names(plan.keep) == {"a5", "a4", "a3"}
    assert names(plan.prune) == {"a2", "a1", "a0"}


def test_latest_n_zero_allows_everything_pruned_when_counts_zero():
    base = datetime(2024, 6, 1, tzinfo=UTC)
    arts = [art("a", base), art("b", base + timedelta(days=1))]
    plan = plan_retention(arts, RetentionPolicy(latest_n=0))
    assert plan.keep == ()
    assert names(plan.prune) == {"a", "b"}


def test_pinned_artifact_survives_zero_counts_and_floor_zero():
    base = datetime(2024, 6, 1, tzinfo=UTC)
    arts = [
        art("old-pinned", base, size=100, pinned=True),
        art("mid", base + timedelta(days=1), size=7),
        art("new", base + timedelta(days=2), size=3),
    ]
    plan = plan_retention(arts, RetentionPolicy(latest_n=0))
    assert names(plan.keep) == {"old-pinned"}
    assert names(plan.protected) == {"old-pinned"}
    assert names(plan.prune) == {"mid", "new"}
    assert plan.reclaimed_bytes == 10


def test_pinned_artifact_overrides_bucket_pruning():
    base = datetime(2024, 6, 1, 10, 0, tzinfo=UTC)
    arts = [
        art("older-same-hour", base, pinned=True),
        art("newer-same-hour", base + timedelta(minutes=5)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=1, latest_n=0))
    assert names(plan.keep) == {"older-same-hour", "newer-same-hour"}
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_pinned_does_not_count_toward_bucket_limit_but_is_kept():
    base = datetime(2024, 6, 1, tzinfo=UTC)
    arts = [
        art("p", base, pinned=True),
        art("x", base + timedelta(days=1)),
        art("y", base + timedelta(days=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, latest_n=0))
    assert names(plan.keep) == {"p", "y"}
    assert names(plan.prune) == {"x"}


def test_no_pinned_or_protected_artifact_in_prune_set():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [
        art(f"a{i}", base + timedelta(hours=7 * i), size=i + 1, pinned=(i % 4 == 0))
        for i in range(30)
    ]
    policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1, latest_n=2)
    plan = plan_retention(arts, policy)
    protected_names = names(plan.protected)
    assert all(not a.pinned for a in plan.prune)
    assert not (names(plan.prune) & protected_names)
    assert names(plan.prune) | names(plan.keep) == names(arts)
    assert not (names(plan.prune) & names(plan.keep))


def test_reclaimed_bytes_sums_pruned_sizes_only():
    base = datetime(2024, 6, 1, tzinfo=UTC)
    arts = [
        art("a", base, size=1000),
        art("b", base + timedelta(days=1), size=200),
        art("c", base + timedelta(days=2), size=30),
    ]
    plan = plan_retention(arts, RetentionPolicy(latest_n=1))
    assert names(plan.prune) == {"a", "b"}
    assert plan.reclaimed_bytes == 1200


def test_reclaimed_bytes_zero_when_nothing_pruned():
    base = datetime(2024, 6, 1, tzinfo=UTC)
    arts = [art("a", base, size=50)]
    plan = plan_retention(arts, RetentionPolicy(latest_n=1))
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_empty_input():
    plan = plan_retention([], RetentionPolicy(daily=3))
    assert plan.keep == () and plan.prune == () and plan.reclaimed_bytes == 0


def test_duplicate_names_rejected():
    base = datetime(2024, 6, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="unique"):
        plan_retention([art("a", base), art("a", base)])


def test_negative_size_rejected():
    with pytest.raises(ValueError, match="size_bytes"):
        Artifact("a", datetime(2024, 1, 1, tzinfo=UTC), size_bytes=-1)


@pytest.mark.parametrize("field", ["hourly", "daily", "weekly", "monthly", "latest_n"])
def test_negative_policy_counts_rejected(field):
    with pytest.raises(ValueError, match="non-negative"):
        RetentionPolicy(**{field: -1})
