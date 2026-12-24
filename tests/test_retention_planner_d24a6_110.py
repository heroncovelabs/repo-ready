from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d24a6_110 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


def hourly_series(count: int, start: datetime, size: int = 100) -> list[Artifact]:
    return [
        Artifact(f"build-{i:03d}", start + timedelta(hours=i), size) for i in range(count)
    ]


def test_hourly_keeps_newest_per_hour_and_prunes_rest() -> None:
    artifacts = [
        Artifact("a", at(2026, 1, 1, 10, 5), 10),
        Artifact("b", at(2026, 1, 1, 10, 50), 10),
        Artifact("c", at(2026, 1, 1, 11, 0), 10),
        Artifact("d", at(2026, 1, 1, 12, 30), 10),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
    assert names(plan.keep) == ["d", "c"]
    assert names(plan.prune) == ["b", "a"]
    assert plan.reasons == {"d": ("hourly",), "c": ("hourly",)}


def test_daily_bucket_boundary_at_utc_midnight() -> None:
    artifacts = [
        Artifact("before", at(2026, 3, 1, 23, 59, 59), 1),
        Artifact("after", at(2026, 3, 2, 0, 0, 0), 1),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
    assert names(plan.keep) == ["after", "before"]
    assert plan.prune == ()


def test_weekly_bucket_boundary_is_iso_monday() -> None:
    artifacts = [
        Artifact("sat", at(2026, 3, 7, 12), 1),
        Artifact("sun", at(2026, 3, 8, 12), 1),
        Artifact("mon", at(2026, 3, 9, 0), 1),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
    assert names(plan.keep) == ["mon", "sun"]
    assert names(plan.prune) == ["sat"]


def test_monthly_bucket_boundary() -> None:
    artifacts = [
        Artifact("jan-early", at(2026, 1, 2), 1),
        Artifact("jan-end", at(2026, 1, 31, 23, 59), 1),
        Artifact("feb-start", at(2026, 2, 1, 0, 0), 1),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
    assert names(plan.keep) == ["feb-start", "jan-end"]
    assert names(plan.prune) == ["jan-early"]


def test_non_utc_timestamps_are_bucketed_in_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    # 01:30 at UTC+2 is 23:30 UTC on the previous day.
    artifacts = [
        Artifact("local", at(2026, 5, 2, 1, 30, tz=plus_two), 1),
        Artifact("utc", at(2026, 5, 1, 22, 0), 1),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(daily=5, keep_latest=0))
    assert names(plan.keep) == ["local"]
    assert names(plan.prune) == ["utc"]
    assert plan.keep[0].created_utc == at(2026, 5, 1, 23, 30)


def test_naive_timestamp_rejected() -> None:
    with pytest.raises(ValueError, match="naive"):
        Artifact("naive", datetime(2026, 1, 1), 1)


def test_periods_combine_and_record_reasons() -> None:
    artifacts = hourly_series(72, at(2026, 4, 1))
    plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=3, keep_latest=0))
    assert names(plan.keep) == ["build-071", "build-070", "build-069", "build-047", "build-023"]
    assert plan.reasons["build-071"] == ("hourly", "daily")
    assert plan.reasons["build-047"] == ("daily",)
    assert len(plan.prune) == 67


def test_pinned_artifacts_kept_with_zero_counts() -> None:
    artifacts = hourly_series(5, at(2026, 1, 1))
    artifacts[1] = Artifact("build-001", artifacts[1].created_at, 100, pinned=True)
    plan = plan_retention(artifacts, RetentionPolicy(keep_latest=0))
    assert names(plan.keep) == ["build-001"]
    assert plan.reasons == {"build-001": ("pinned",)}
    assert plan.protected == frozenset({"build-001"})


def test_pinned_overrides_old_artifact_outside_all_buckets() -> None:
    old = Artifact("ancient", at(2020, 1, 1), 500, pinned=True)
    artifacts = [old, *hourly_series(10, at(2026, 1, 1))]
    plan = plan_retention(artifacts, RetentionPolicy(hourly=2, monthly=1))
    assert "ancient" in names(plan.keep)
    assert "ancient" not in names(plan.prune)


def test_latest_safety_floor_with_zero_counts() -> None:
    artifacts = hourly_series(6, at(2026, 1, 1))
    plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
    assert names(plan.keep) == ["build-005", "build-004"]
    assert plan.protected == frozenset({"build-005", "build-004"})
    assert len(plan.prune) == 4


def test_default_policy_keeps_latest_artifact() -> None:
    plan = plan_retention(hourly_series(3, at(2026, 1, 1)), RetentionPolicy())
    assert names(plan.keep) == ["build-002"]


def test_reclaimed_bytes() -> None:
    artifacts = [
        Artifact("new", at(2026, 1, 3), 1_000),
        Artifact("mid", at(2026, 1, 2), 2_500),
        Artifact("old", at(2026, 1, 1), 4_000),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
    assert plan.reclaimed_bytes == 6_500
    assert plan.retained_bytes == 1_000


def test_reclaimed_bytes_zero_when_everything_kept() -> None:
    plan = plan_retention(hourly_series(4, at(2026, 1, 1)), RetentionPolicy(hourly=10))
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_empty_input() -> None:
    plan = plan_retention([], RetentionPolicy(hourly=1))
    assert plan.keep == () and plan.prune == () and plan.reclaimed_bytes == 0


def test_no_protected_artifact_ever_pruned() -> None:
    artifacts = hourly_series(200, at(2026, 1, 1))
    artifacts = [
        Artifact(a.name, a.created_at, a.size_bytes, pinned=(i % 17 == 0))
        for i, a in enumerate(artifacts)
    ]
    plan = plan_retention(artifacts, RetentionPolicy(hourly=4, daily=3, weekly=2, keep_latest=3))
    pruned = set(names(plan.prune))
    assert not pruned & plan.protected
    assert not any(a.pinned for a in plan.prune)
    assert len(plan.keep) + len(plan.prune) == 200


def test_verify_plan_rejects_pruned_pinned_or_protected() -> None:
    pinned = Artifact("p", at(2026, 1, 1), 1, pinned=True)
    with pytest.raises(ValueError, match="'p'"):
        verify_plan(RetentionPlan(keep=(), prune=(pinned,)))
    plain = Artifact("q", at(2026, 1, 1), 1)
    with pytest.raises(ValueError, match="'q'"):
        verify_plan(RetentionPlan(keep=(), prune=(plain,), protected=frozenset({"q"})))


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError, match="daily"):
        RetentionPolicy(daily=-1)
    with pytest.raises(ValueError, match="negative size"):
        Artifact("x", at(2026, 1, 1), -1)
    dup = [Artifact("x", at(2026, 1, 1), 1), Artifact("x", at(2026, 1, 2), 1)]
    with pytest.raises(ValueError, match="unique"):
        plan_retention(dup, RetentionPolicy())
