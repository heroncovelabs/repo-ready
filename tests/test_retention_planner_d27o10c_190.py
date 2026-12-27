from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d27o10c_190 import (
    Artifact,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)  # Friday


def art(name, when, size=10):
    return Artifact(name=name, created_at=when, size_bytes=size)


def only(policy_kwargs, artifacts, pinned=()):
    return plan_retention(artifacts, RetentionPolicy(**policy_kwargs), pinned=pinned)


# C1: classification by hourly / daily / weekly / monthly counts

def test_hourly_keeps_newest_per_recent_hour():
    arts = [art("h10a", BASE.replace(hour=10, minute=5)),
            art("h10b", BASE.replace(hour=10, minute=50)),
            art("h11", BASE.replace(hour=11))]
    plan = only({"hourly": 2, "daily": 0, "weekly": 0, "monthly": 0, "min_latest": 0}, arts)
    assert plan.keep == ("h11", "h10b")
    assert plan.prune == ("h10a",)
    assert plan.reasons["h10b"] == ("hourly",)


def test_daily_keeps_newest_per_recent_day():
    arts = [art("d1a", datetime(2024, 3, 14, 1, tzinfo=UTC)),
            art("d1b", datetime(2024, 3, 14, 22, tzinfo=UTC)),
            art("d2", datetime(2024, 3, 15, 1, tzinfo=UTC))]
    plan = only({"hourly": 0, "daily": 2, "weekly": 0, "monthly": 0, "min_latest": 0}, arts)
    assert set(plan.keep) == {"d2", "d1b"}
    assert plan.prune == ("d1a",)


def test_weekly_keeps_newest_per_iso_week():
    arts = [art("w1", datetime(2024, 3, 4, 9, tzinfo=UTC)),   # ISO week 10
            art("w2a", datetime(2024, 3, 11, 9, tzinfo=UTC)),  # ISO week 11
            art("w2b", datetime(2024, 3, 17, 9, tzinfo=UTC))]  # ISO week 11
    plan = only({"hourly": 0, "daily": 0, "weekly": 2, "monthly": 0, "min_latest": 0}, arts)
    assert set(plan.keep) == {"w2b", "w1"}
    assert plan.prune == ("w2a",)


def test_monthly_keeps_newest_per_recent_month():
    arts = [art("jan", datetime(2024, 1, 31, 23, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 10, tzinfo=UTC)),
            art("mar", datetime(2024, 3, 1, tzinfo=UTC))]
    plan = only({"hourly": 0, "daily": 0, "weekly": 0, "monthly": 2, "min_latest": 0}, arts)
    assert set(plan.keep) == {"mar", "feb"}
    assert plan.prune == ("jan",)


def test_gfs_union_of_granularities():
    arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(60)]
    plan = only({"hourly": 0, "daily": 3, "weekly": 0, "monthly": 0, "min_latest": 0}, arts)
    assert plan.keep == ("a0", "a1", "a2")
    assert len(plan.prune) == 57


# C2: pinned artifacts and latest-N floor survive zero counts

def test_zero_counts_keep_only_latest_floor():
    arts = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(6)]
    plan = only({"hourly": 0, "daily": 0, "weekly": 0, "monthly": 0, "min_latest": 2}, arts)
    assert plan.keep == ("a0", "a1")
    assert plan.reasons["a0"] == ("latest",)


def test_zero_counts_and_no_floor_still_keep_pins():
    arts = [art("old", BASE - timedelta(days=400)), art("new", BASE)]
    plan = only({"hourly": 0, "daily": 0, "weekly": 0, "monthly": 0, "min_latest": 0},
                arts, pinned=["old"])
    assert plan.keep == ("old",)
    assert plan.prune == ("new",)
    assert plan.reclaimed_bytes == 10


def test_pinned_artifact_overrides_bucket_pruning():
    arts = [art("pinned_old", BASE - timedelta(days=90)),
            art("recent", BASE)]
    plan = only({"hourly": 1, "daily": 1, "weekly": 1, "monthly": 1, "min_latest": 0},
                arts, pinned=["pinned_old"])
    assert "pinned_old" in plan.keep
    assert plan.reasons["pinned_old"] == ("pinned",)
    assert plan.prune == ()


def test_pinned_artifact_is_not_reclaimed():
    arts = [art("p", BASE - timedelta(days=90), size=500), art("x", BASE, size=7)]
    plan = only({"hourly": 0, "daily": 0, "weekly": 0, "monthly": 0, "min_latest": 1},
                arts, pinned=["p"])
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_unknown_pin_is_ignored():
    plan = only({"hourly": 0, "daily": 0, "weekly": 0, "monthly": 0, "min_latest": 0},
                [art("a", BASE)], pinned=["ghost"])
    assert plan.keep == ()
    assert plan.prune == ("a",)


# C3: byte reclamation and safety invariant

def test_reclaimed_bytes_sums_only_pruned_sizes():
    arts = [art("a", BASE, size=100),
            art("b", BASE - timedelta(hours=1), size=250),
            art("c", BASE - timedelta(hours=2), size=1000),
            art("d", BASE - timedelta(hours=3), size=4096)]
    plan = only({"hourly": 1, "daily": 0, "weekly": 0, "monthly": 0, "min_latest": 1}, arts)
    assert plan.keep == ("a",)
    assert plan.prune == ("b", "c", "d")
    assert plan.reclaimed_bytes == 250 + 1000 + 4096


def test_reclaimed_bytes_zero_when_nothing_pruned():
    plan = only({"hourly": 0, "daily": 0, "weekly": 0, "monthly": 0, "min_latest": 5},
                [art("a", BASE, size=999)])
    assert plan.reclaimed_bytes == 0
    assert plan.prune == ()


def test_pinned_and_floor_never_in_prune_set():
    arts = [art(f"a{i}", BASE - timedelta(days=i * 40), size=i + 1) for i in range(10)]
    plan = only({"hourly": 0, "daily": 0, "weekly": 0, "monthly": 0, "min_latest": 2},
                arts, pinned=["a5", "a7"])
    protected = {"a0", "a1", "a5", "a7"}
    assert protected <= set(plan.keep)
    assert not protected & set(plan.prune)
    assert plan.reclaimed_bytes == sum(i + 1 for i in range(10) if f"a{i}" in plan.prune)


def test_safety_check_rejects_doomed_pin():
    from repo_ready.retention_planner_d27o10c_190 import _check_safety

    with pytest.raises(RetentionSafetyError):
        _check_safety(("p",), {"p"}, set())


def test_safety_check_rejects_doomed_floor():
    from repo_ready.retention_planner_d27o10c_190 import _check_safety

    with pytest.raises(RetentionSafetyError):
        _check_safety(("f",), set(), {"f"})


# C4: timezone, bucket boundaries, pins, byte reclamation

def test_offset_timestamps_normalised_to_utc_buckets():
    plus_two = timezone(timedelta(hours=2))
    # 00:30 at +02:00 is 22:30 UTC the previous day -> same UTC day as 23:00 UTC.
    a = art("local", datetime(2024, 3, 16, 0, 30, tzinfo=plus_two))
    b = art("utc", datetime(2024, 3, 15, 23, 0, tzinfo=UTC))
    plan = only({"hourly": 0, "daily": 1, "weekly": 0, "monthly": 0, "min_latest": 0}, [a, b])
    assert plan.keep == ("utc",)  # newer instant (23:00 UTC) wins the 15 March bucket
    assert plan.prune == ("local",)


def test_naive_datetime_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact("n", datetime(2024, 3, 15, 12, 0), 1)


def test_day_boundary_at_utc_midnight():
    before = art("before", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC))
    after = art("after", datetime(2024, 3, 15, 0, 0, 0, tzinfo=UTC))
    plan = only({"hourly": 0, "daily": 2, "weekly": 0, "monthly": 0, "min_latest": 0},
                [before, after])
    assert set(plan.keep) == {"before", "after"}


def test_week_boundary_monday_starts_new_iso_week():
    sunday = art("sun", datetime(2024, 3, 17, 23, 59, tzinfo=UTC))   # ISO week 11
    monday = art("mon", datetime(2024, 3, 18, 0, 0, tzinfo=UTC))     # ISO week 12
    plan = only({"hourly": 0, "daily": 0, "weekly": 2, "monthly": 0, "min_latest": 0},
                [sunday, monday])
    assert set(plan.keep) == {"sun", "mon"}


def test_month_boundary_and_year_rollover():
    dec = art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC))
    jan = art("jan", datetime(2024, 1, 1, 0, 0, tzinfo=UTC))
    plan = only({"hourly": 0, "daily": 0, "weekly": 0, "monthly": 2, "min_latest": 0},
                [dec, jan])
    assert set(plan.keep) == {"dec", "jan"}


def test_hour_boundary():
    a = art("h9", datetime(2024, 3, 15, 9, 59, 59, tzinfo=UTC))
    b = art("h10", datetime(2024, 3, 15, 10, 0, 0, tzinfo=UTC))
    plan = only({"hourly": 2, "daily": 0, "weekly": 0, "monthly": 0, "min_latest": 0}, [a, b])
    assert set(plan.keep) == {"h9", "h10"}


def test_duplicate_names_rejected():
    with pytest.raises(ValueError, match="unique"):
        plan_retention([art("x", BASE), art("x", BASE)], RetentionPolicy())


def test_negative_policy_rejected():
    with pytest.raises(ValueError):
        RetentionPolicy(daily=-1)


def test_negative_size_rejected():
    with pytest.raises(ValueError):
        Artifact("x", BASE, -1)
