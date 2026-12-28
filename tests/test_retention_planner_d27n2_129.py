from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d27n2_129 import (
    Artifact,
    RetentionPolicy,
    RetentionSafetyError,
    _verify_safety,
    plan_retention,
)

UTC = timezone.utc


def at(*parts: int, tz: timezone = UTC) -> datetime:
    return datetime(*parts, tzinfo=tz)


def art(name: str, created_at: datetime, size: int = 100, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=created_at, size_bytes=size, pinned=pinned)


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


def test_hourly_keeps_newest_artifact_per_hour():
    artifacts = [
        art("a", at(2026, 12, 28, 10, 5)),
        art("b", at(2026, 12, 28, 10, 50)),
        art("c", at(2026, 12, 28, 11, 0)),
        art("d", at(2026, 12, 28, 9, 59, 59)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(hourly=2, keep_latest=0))
    assert names(plan.keep) == ["c", "b"]
    assert names(plan.prune) == ["a", "d"]
    assert plan.reasons == {"c": ("hourly",), "b": ("hourly",)}


def test_daily_bucket_boundary_at_utc_midnight():
    artifacts = [
        art("late", at(2026, 12, 27, 23, 59, 59)),
        art("early", at(2026, 12, 28, 0, 0, 0)),
        art("older", at(2026, 12, 27, 12, 0)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
    assert names(plan.keep) == ["early", "late"]
    assert names(plan.prune) == ["older"]


def test_weekly_uses_iso_weeks_across_year_end():
    # 2026-12-31 and 2027-01-02 share ISO week 53 of 2026; 2026-12-27 is a Sunday.
    artifacts = [
        art("sat", at(2027, 1, 2, 8)),
        art("thu", at(2026, 12, 31, 8)),
        art("mon", at(2026, 12, 28, 0)),
        art("sun", at(2026, 12, 27, 23)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(weekly=2, keep_latest=0))
    assert names(plan.keep) == ["sat", "sun"]
    assert names(plan.prune) == ["thu", "mon"]


def test_monthly_bucket_boundary():
    artifacts = [
        art("jan", at(2027, 1, 1, 0)),
        art("dec-end", at(2026, 12, 31, 23, 59)),
        art("dec-start", at(2026, 12, 1, 0)),
        art("nov", at(2026, 11, 30, 23)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(monthly=2, keep_latest=0))
    assert names(plan.keep) == ["jan", "dec-end"]
    assert names(plan.prune) == ["dec-start", "nov"]


def test_tiers_combine_and_record_every_reason():
    start = at(2026, 12, 28, 12)
    artifacts = [art(f"h{i}", start - timedelta(hours=i)) for i in range(48)]
    plan = plan_retention(artifacts, RetentionPolicy(hourly=3, daily=2, keep_latest=1))
    assert names(plan.keep) == ["h0", "h1", "h2", "h13"]
    assert plan.reasons["h0"] == ("latest", "hourly", "daily")
    assert plan.reasons["h13"] == ("daily",)
    assert len(plan.prune) == 44


def test_offset_timestamps_are_bucketed_in_utc():
    plus_two = timezone(timedelta(hours=2))
    artifacts = [
        # 00:30+02:00 is 22:30 UTC on the previous day.
        art("local-midnight", at(2026, 12, 28, 0, 30, tz=plus_two)),
        art("utc-morning", at(2026, 12, 27, 10, 0)),
        art("utc-today", at(2026, 12, 28, 1, 0)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(daily=2, keep_latest=0))
    assert names(plan.keep) == ["utc-today", "local-midnight"]
    assert names(plan.prune) == ["utc-morning"]


def test_naive_timestamp_is_rejected():
    with pytest.raises(ValueError, match="naive"):
        art("naive", datetime(2026, 12, 28, 10))


def test_zero_counts_still_keep_latest_floor_and_pins():
    artifacts = [
        art("new", at(2026, 12, 28, 3)),
        art("mid", at(2026, 12, 28, 2)),
        art("old", at(2026, 12, 1, 0), pinned=True),
        art("oldest", at(2026, 11, 1, 0)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
    assert names(plan.keep) == ["new", "mid", "old"]
    assert plan.reasons["old"] == ("pinned",)
    assert names(plan.prune) == ["oldest"]


def test_pinned_overrides_tier_that_would_prune():
    artifacts = [
        art("keep", at(2026, 12, 28, 10, 30)),
        art("pinned", at(2026, 12, 28, 10, 10), pinned=True),
        art("drop", at(2026, 12, 28, 10, 0)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(hourly=1, keep_latest=0))
    assert names(plan.keep) == ["keep", "pinned"]
    assert names(plan.prune) == ["drop"]
    assert not any(artifact.pinned for artifact in plan.prune)


def test_reclaimed_bytes_sums_pruned_sizes():
    artifacts = [
        art("a", at(2026, 12, 28, 3), size=1_000),
        art("b", at(2026, 12, 28, 2), size=2_500, pinned=True),
        art("c", at(2026, 12, 28, 1), size=4_000),
        art("d", at(2026, 12, 28, 0), size=0),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(keep_latest=1))
    assert names(plan.prune) == ["c", "d"]
    assert plan.reclaimed_bytes == 4_000
    assert plan.retained_bytes == 3_500


def test_empty_input_reclaims_nothing():
    plan = plan_retention([], RetentionPolicy(daily=7))
    assert plan.keep == () and plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_safety_check_rejects_pruning_protected_artifacts():
    pinned = art("pinned", at(2026, 12, 28, 1), pinned=True)
    latest = art("latest", at(2026, 12, 28, 2))
    with pytest.raises(RetentionSafetyError, match="pinned"):
        _verify_safety((pinned,), [])
    with pytest.raises(RetentionSafetyError, match="latest"):
        _verify_safety((latest,), [latest])


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError, match="daily"):
        RetentionPolicy(daily=-1)
    with pytest.raises(ValueError, match="negative size"):
        art("x", at(2026, 12, 28), size=-1)
    duplicate = [art("x", at(2026, 12, 28, 1)), art("x", at(2026, 12, 28, 2))]
    with pytest.raises(ValueError, match="unique"):
        plan_retention(duplicate, RetentionPolicy())
