from datetime import datetime, timezone

import pytest

from repo_ready.retention_planner_d26o7c_179 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

def artifact(
    name: str, timestamp: str, size: int = 1, *, pinned: bool = False
) -> Artifact:
    return Artifact(name, datetime.fromisoformat(timestamp), size, pinned)

@pytest.mark.parametrize(
    ("tier", "newest", "same_bucket", "previous_bucket"),
    [
        ("hourly", "2024-06-03T10:01", "2024-06-03T10:00", "2024-06-03T09:59"),
        ("daily", "2024-06-03T00:01", "2024-06-03T00:00", "2024-06-02T23:59"),
        # Jan 1 and Jan 3 belong to the same ISO week in this calendar year.
        ("weekly", "2021-01-03T23:59", "2021-01-01T00:00", "2020-12-27T23:59"),
        ("weekly", "2021-01-04T00:01", "2021-01-04T00:00", "2021-01-03T23:59"),
        ("monthly", "2024-03-01T00:01", "2024-03-01T00:00", "2024-02-29T23:59"),
    ],
)
def test_each_tier_keeps_newest_per_occupied_bucket(
    tier: str, newest: str, same_bucket: str, previous_bucket: str
) -> None:
    latest = artifact("latest", newest + "Z", 100)
    duplicate = artifact("duplicate", same_bucket + "Z", 20)
    previous = artifact("previous", previous_bucket + "Z", 50)
    assert latest.timestamp.tzinfo is timezone.utc

    plan = plan_retention(
        (a for a in (duplicate, previous, latest)),
        RetentionPolicy(min_latest=0, **{tier: 2}),
    )

    assert plan == RetentionPlan((latest, previous), (duplicate,), 20)

def test_offset_timestamps_are_bucketed_and_sorted_in_utc() -> None:
    latest = artifact("latest", "2024-02-01T00:05:00Z")
    same_utc_day = artifact("same", "2024-01-31T19:01:00-05:00", 17)
    previous_utc_day = artifact("previous", "2024-02-01T00:55:00+01:00")

    plan = plan_retention(
        [previous_utc_day, same_utc_day, latest],
        RetentionPolicy(daily=2, min_latest=0),
    )

    assert plan == RetentionPlan((latest, previous_utc_day), (same_utc_day,), 17)

def test_tiers_combine_without_consuming_each_others_quotas() -> None:
    latest = artifact("latest", "2024-03-20T12:30Z")
    same_hour = artifact("same-hour", "2024-03-20T12:01Z", 12)
    previous_hour = artifact("previous-hour", "2024-03-20T11:59Z")
    previous_day = artifact("previous-day", "2024-03-19T23:59Z")
    previous_week = artifact("previous-week", "2024-03-17T23:59Z")
    previous_month = artifact("previous-month", "2024-02-29T23:59Z")
    older = artifact("older", "2024-02-01T00:00Z", 20)

    plan = plan_retention(
        [older, previous_month, previous_week, previous_day, previous_hour, same_hour, latest],
        RetentionPolicy(hourly=2, daily=2, weekly=2, monthly=2, min_latest=0),
    )

    assert plan == RetentionPlan(
        (latest, previous_hour, previous_day, previous_week, previous_month),
        (same_hour, older),
        32,
    )

def test_pins_and_latest_floor_override_zero_retention() -> None:
    latest = artifact("latest", "2024-04-05T00:00Z", 100, pinned=True)
    second = artifact("second", "2024-04-04T00:00Z", 80)
    removable = artifact("removable", "2024-04-03T00:00Z", 11)
    pinned = artifact("pinned", "2024-04-02T00:00Z", 500, pinned=True)
    older = artifact("older", "2024-04-01T00:00Z", 29)

    plan = plan_retention(
        [older, second, pinned, latest, removable],
        RetentionPolicy(min_latest=2),
    )

    assert plan == RetentionPlan((latest, second, pinned), (removable, older), 40)

def test_pin_does_not_displace_newest_artifact_in_its_bucket() -> None:
    latest = artifact("latest", "2024-05-10T12:59Z")
    pinned = artifact("pinned", "2024-05-10T12:30Z", 50, pinned=True)
    older = artifact("older", "2024-05-10T12:01Z", 19)

    plan = plan_retention([pinned, older, latest], RetentionPolicy(hourly=1, min_latest=0))

    assert plan == RetentionPlan((latest, pinned), (older,), 19)

def test_sparse_buckets_and_equal_instants() -> None:
    first = artifact("a", "2024-06-03T10:02Z")
    tied = artifact("b", "2024-06-03T11:02+01:00", 7)
    distant = artifact("old", "2024-01-01T10:00Z")
    policy = RetentionPolicy(hourly=2, min_latest=0)

    assert plan_retention([tied, distant, first], policy) == RetentionPlan(
        (first, distant), (tied,), 7
    )
    assert plan_retention([first, tied], RetentionPolicy()) == RetentionPlan(
        (first,), (tied,), 7
    )

def test_empty_inventory_and_floor_larger_than_inventory() -> None:
    policy = RetentionPolicy(min_latest=10)
    only = artifact("only", "2024-04-01T00:00Z", 50)

    assert plan_retention([], policy) == RetentionPlan((), (), 0)
    assert plan_retention([only], policy) == RetentionPlan((only,), (), 0)

def test_duplicate_ids_are_rejected_even_when_one_record_is_pinned() -> None:
    pinned = artifact("same-id", "2024-04-01T00:00Z", pinned=True)
    unpinned = artifact("same-id", "2024-04-02T00:00Z")

    with pytest.raises(ValueError, match="duplicate artifact_id"):
        plan_retention([pinned, unpinned], RetentionPolicy())

def test_rejects_naive_timestamps_and_invalid_counts_or_sizes() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        artifact("naive", "2024-04-01T00:00")
    with pytest.raises(ValueError, match="size_bytes"):
        artifact("negative", "2024-04-01T00:00Z", -1)
    with pytest.raises(ValueError, match="weekly"):
        RetentionPolicy(weekly=-1)
    with pytest.raises(ValueError, match="min_latest"):
        RetentionPolicy(min_latest=True)
