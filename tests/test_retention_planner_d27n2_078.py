from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d27n2_078 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name, ts, size, pinned)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


def hourly_series(count: int, start: datetime) -> list[Artifact]:
    return [art(f"build-{i}", start + timedelta(hours=i)) for i in range(count)]


def test_hourly_keeps_newest_n_hours():
    artifacts = hourly_series(6, datetime(2026, 1, 1, tzinfo=UTC))
    plan = plan_retention(artifacts, RetentionPolicy(hourly=3, keep_latest=0))
    assert names(plan.keep) == ["build-5", "build-4", "build-3"]
    assert names(plan.prune) == ["build-2", "build-1", "build-0"]


def test_newest_artifact_in_bucket_is_kept():
    artifacts = [
        art("early", datetime(2026, 1, 1, 10, 5, tzinfo=UTC)),
        art("late", datetime(2026, 1, 1, 10, 55, tzinfo=UTC)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
    assert names(plan.keep) == ["late"]
    assert names(plan.prune) == ["early"]


def test_daily_bucket_boundary_at_midnight_utc():
    artifacts = [
        art("before", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC)),
        art("after", datetime(2026, 3, 2, 0, 0, 0, tzinfo=UTC)),
        art("older", datetime(2026, 3, 1, 1, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
    assert names(plan.keep) == ["after", "before"]
    assert names(plan.prune) == ["older"]


def test_weekly_buckets_use_iso_weeks():
    # 2026-01-04 is a Sunday; 2026-01-05 starts a new ISO week.
    artifacts = [
        art("sun", datetime(2026, 1, 4, 12, tzinfo=UTC)),
        art("sat", datetime(2026, 1, 3, 12, tzinfo=UTC)),
        art("mon", datetime(2026, 1, 5, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
    assert names(plan.keep) == ["mon", "sun"]
    assert names(plan.prune) == ["sat"]


def test_monthly_bucket_boundary():
    artifacts = [
        art("jan-31", datetime(2026, 1, 31, 23, 59, tzinfo=UTC)),
        art("feb-01", datetime(2026, 2, 1, 0, 0, tzinfo=UTC)),
        art("jan-15", datetime(2026, 1, 15, tzinfo=UTC)),
        art("dec-31", datetime(2025, 12, 31, tzinfo=UTC)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
    assert names(plan.keep) == ["feb-01", "jan-31"]
    assert names(plan.prune) == ["jan-15", "dec-31"]


def test_periods_combine_and_record_reasons():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    artifacts = [art(f"d{i}", start + timedelta(days=i)) for i in range(40)]
    plan = plan_retention(artifacts, RetentionPolicy(daily=3, monthly=2, keep_latest=0))
    assert names(plan.keep) == ["d39", "d38", "d37", "d30"]
    assert plan.reasons["d39"] == ("daily", "monthly")
    assert plan.reasons["d30"] == ("monthly",)
    assert len(plan.prune) == 36


def test_non_utc_offsets_are_bucketed_in_utc():
    plus_two = timezone(timedelta(hours=2))
    artifacts = [
        # 2026-05-02 01:00 +02:00 is 2026-05-01 23:00 UTC.
        art("local-next-day", datetime(2026, 5, 2, 1, 0, tzinfo=plus_two)),
        art("utc-same-day", datetime(2026, 5, 1, 22, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(daily=1, keep_latest=0))
    assert names(plan.keep) == ["local-next-day"]
    assert names(plan.prune) == ["utc-same-day"]


def test_naive_timestamps_are_rejected():
    with pytest.raises(ValueError, match="naive"):
        plan_retention([art("naive", datetime(2026, 1, 1))], RetentionPolicy())


def test_duplicate_names_and_negative_sizes_are_rejected():
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="duplicate"):
        plan_retention([art("a", ts), art("a", ts)], RetentionPolicy())
    with pytest.raises(ValueError, match="negative"):
        plan_retention([art("a", ts, size=-1)], RetentionPolicy())


@pytest.mark.parametrize("field", ["hourly", "daily", "weekly", "monthly", "keep_latest"])
def test_policy_rejects_negative_counts(field):
    with pytest.raises(ValueError, match=field):
        RetentionPolicy(**{field: -1})


def test_pinned_artifacts_survive_zero_counts():
    artifacts = hourly_series(5, datetime(2026, 1, 1, tzinfo=UTC))
    artifacts[0] = art("build-0", artifacts[0].created_at, pinned=True)
    plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
    assert names(plan.keep) == ["build-0"]
    assert plan.reasons["build-0"] == ("pinned",)
    assert plan.protected == {"build-0"}


def test_pinned_overrides_bucket_pruning():
    artifacts = [
        art("newer", datetime(2026, 1, 1, 10, 50, tzinfo=UTC)),
        art("pinned-older", datetime(2026, 1, 1, 10, 10, tzinfo=UTC), pinned=True),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
    assert names(plan.keep) == ["newer", "pinned-older"]
    assert plan.prune == ()


def test_latest_floor_survives_zero_counts():
    artifacts = hourly_series(5, datetime(2026, 1, 1, tzinfo=UTC))
    plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
    assert names(plan.keep) == ["build-4", "build-3"]
    assert plan.protected == {"build-4", "build-3"}


def test_default_policy_keeps_only_latest():
    artifacts = hourly_series(3, datetime(2026, 1, 1, tzinfo=UTC))
    plan = plan_retention(artifacts, RetentionPolicy())
    assert names(plan.keep) == ["build-2"]


def test_reclaimed_bytes_sum_pruned_sizes():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    artifacts = [
        art("a", start, size=1_000),
        art("b", start + timedelta(hours=1), size=2_500, pinned=True),
        art("c", start + timedelta(hours=2), size=300),
        art("d", start + timedelta(hours=3), size=4_000),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
    assert names(plan.prune) == ["c", "a"]
    assert plan.reclaimed_bytes == 1_300


def test_reclaimed_bytes_zero_when_nothing_pruned():
    plan = plan_retention([], RetentionPolicy())
    assert plan.keep == () and plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_no_protected_artifact_is_ever_pruned():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    artifacts = [
        art(f"b{i}", start + timedelta(hours=7 * i), pinned=i % 5 == 0) for i in range(60)
    ]
    for policy in (
        RetentionPolicy(keep_latest=0),
        RetentionPolicy(keep_latest=3),
        RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, keep_latest=1),
    ):
        plan = plan_retention(artifacts, policy)
        pruned = set(names(plan.prune))
        assert pruned.isdisjoint(plan.protected)
        assert not any(artifact.pinned for artifact in plan.prune)
        assert pruned.isdisjoint(names(plan.keep))
        assert len(plan.keep) + len(plan.prune) == len(artifacts)


def test_verify_plan_rejects_pruned_pinned_artifact():
    pinned = art("pinned", datetime(2026, 1, 1, tzinfo=UTC), pinned=True)
    with pytest.raises(AssertionError, match="pinned"):
        verify_plan(RetentionPlan(keep=(), prune=(pinned,)), RetentionPolicy(keep_latest=0))


def test_verify_plan_rejects_pruned_latest_artifact():
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    old, new = art("old", ts), art("new", ts + timedelta(hours=1))
    with pytest.raises(AssertionError, match="latest"):
        verify_plan(RetentionPlan(keep=(old,), prune=(new,)), RetentionPolicy(keep_latest=1))
