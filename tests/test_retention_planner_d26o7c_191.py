from datetime import datetime

import pytest

from repo_ready.retention_planner_d26o7c_191 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

def _artifact(
    name: str, timestamp: str, size_bytes: int = 1, *, pinned: bool = False
) -> Artifact:
    return Artifact(name, datetime.fromisoformat(timestamp), size_bytes, pinned)

@pytest.mark.parametrize(
    ("tier", "newest", "same_bucket", "previous", "outside"),
    [
        (
            "hourly",
            "2025-01-02T01:30:00Z",
            "2025-01-02T01:00:00Z",
            "2025-01-02T00:59:59Z",
            "2025-01-01T22:59:59Z",
        ),
        (
            "daily",
            "2025-01-02T01:30:00Z",
            "2025-01-02T00:00:00Z",
            "2025-01-01T23:59:59Z",
            "2024-12-30T23:59:59Z",
        ),
        (
            "weekly",
            "2024-12-31T23:59:59Z",
            "2024-12-30T00:00:00Z",  # Monday of ISO week 1 of 2025
            "2024-12-29T23:59:59Z",  # Sunday of the preceding ISO week
            "2024-12-15T23:59:59Z",
        ),
        (
            "monthly",
            "2025-01-02T01:30:00Z",
            "2025-01-01T00:00:00Z",
            "2024-12-31T23:59:59Z",
            "2024-10-31T23:59:59Z",
        ),
    ],
)
def test_tier_keeps_newest_in_each_of_two_occupied_buckets(
    tier: str, newest: str, same_bucket: str, previous: str, outside: str
) -> None:
    head = _artifact("head", newest)
    duplicate = _artifact("duplicate", same_bucket)
    prior = _artifact("prior", previous)
    expired = _artifact("expired", outside)

    plan = plan_retention(
        iter([expired, duplicate, head, prior]),
        RetentionPolicy(min_latest=0, **{tier: 2}),
    )

    assert plan.keep == (head, prior)
    assert plan.prune == (duplicate, expired)

def test_offsets_are_normalized_before_sorting_and_bucketing() -> None:
    latest = _artifact("latest", "2025-01-02T00:15:00Z")
    same_day = _artifact("same-day", "2025-01-01T19:05:00-05:00")
    prior_day = _artifact("prior-day", "2025-01-02T00:59:59+01:00")

    plan = plan_retention(
        [prior_day, latest, same_day], RetentionPolicy(daily=2, min_latest=0)
    )

    assert plan.keep == (latest, prior_day)
    assert plan.prune == (same_day,)

def test_all_tiers_are_combined_without_double_counting() -> None:
    latest = _artifact("latest", "2025-03-12T09:45:00Z")
    same_hour = _artifact("same-hour", "2025-03-12T09:10:00Z")
    previous_hour = _artifact("previous-hour", "2025-03-12T08:30:00Z")
    previous_day = _artifact("previous-day", "2025-03-11T10:00:00Z")
    previous_week = _artifact("previous-week", "2025-03-08T10:00:00Z")
    previous_month = _artifact("previous-month", "2025-02-28T10:00:00Z")
    plan = plan_retention(
        [
            previous_month, previous_week, previous_day,
            previous_hour, same_hour, latest,
        ],
        RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, min_latest=0),
    )

    assert plan.keep == (
        latest, previous_hour, previous_day, previous_week, previous_month
    )
    assert plan.prune == (same_hour,)
    assert plan.reclaimed_bytes == same_hour.size_bytes

def test_pins_and_latest_floor_survive_zero_bucket_counts() -> None:
    newest = _artifact("newest", "2025-03-01T12:59:00Z", 100, pinned=True)
    next_newest = _artifact("next-newest", "2025-03-01T12:58:00Z", 200)
    old_pin = _artifact("old-pin", "2024-01-01T00:00:00Z", 300, pinned=True)
    stale = _artifact("stale", "2025-03-01T12:57:00Z", 17)
    older = _artifact("older", "2025-02-28T12:00:00Z", 29)

    plan = plan_retention(
        [stale, newest, old_pin, older, next_newest],
        RetentionPolicy(min_latest=2),
    )

    assert plan.keep == (newest, next_newest, old_pin)
    assert plan.prune == (stale, older)
    assert plan.reclaimed_bytes == 46

def test_pin_does_not_replace_newest_bucket_representative() -> None:
    newest = _artifact("newest", "2025-01-02T12:59:00Z")
    pinned = _artifact("pinned", "2025-01-02T12:30:00Z", pinned=True)
    older = _artifact("older", "2025-01-02T12:00:00Z")

    plan = plan_retention(
        [older, pinned, newest], RetentionPolicy(hourly=1, min_latest=0)
    )

    assert plan.keep == (newest, pinned)
    assert plan.prune == (older,)

def test_equal_instants_have_deterministic_tie_break() -> None:
    first = _artifact("a", "2025-01-01T12:00:00Z")
    second = _artifact("b", "2025-01-01T13:00:00+01:00")
    policy = RetentionPolicy(hourly=1, min_latest=1)

    for inventory in ([first, second], [second, first]):
        plan = plan_retention(inventory, policy)
        assert plan.keep == (first,)
        assert plan.prune == (second,)

def test_floor_larger_than_inventory_keeps_everything() -> None:
    artifact = _artifact("only", "2025-01-01T12:00:00Z", 10)
    plan = plan_retention([artifact], RetentionPolicy(min_latest=5))
    assert plan.keep == (artifact,)
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0

def test_empty_inventory_reclaims_nothing() -> None:
    plan = plan_retention([], RetentionPolicy(hourly=2, min_latest=3))
    assert plan.keep == plan.prune == ()
    assert plan.reclaimed_bytes == 0

def test_duplicate_ids_are_rejected_even_when_one_copy_is_pinned() -> None:
    pinned = _artifact("same", "2025-01-01T12:00:00Z", pinned=True)
    unpinned = _artifact("same", "2025-01-01T13:00:00Z")
    with pytest.raises(ValueError, match="duplicate artifact id"):
        plan_retention([pinned, unpinned], RetentionPolicy())

def test_naive_timestamps_are_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        _artifact("naive", "2025-01-01T12:00:00")

@pytest.mark.parametrize("field", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_policy_rejects_negative_counts(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        RetentionPolicy(**{field: -1})

def test_artifact_rejects_negative_size() -> None:
    with pytest.raises(ValueError, match="size_bytes"):
        _artifact("invalid-size", "2025-01-01T12:00:00Z", -1)
