"""Warm host pool planner for the Graded autoscaler (public repo and private repo queues).

Pure standard library, deterministic. Given queue depth, a min-hot floor and an
idle window, compute scale-up and idle scale-down actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

SCALE_UP = "scale_up"
SCALE_DOWN = "scale_down"
NONE = "none"


@dataclass(frozen=True)
class WarmPoolPlan:
    action: str
    count: int
    target_hosts: int
    retire: tuple[str, ...]


def _check_int(name: str, value: object, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def plan_warm_pool(
    queue_depth: int,
    hot_hosts: int,
    min_hot: int,
    idle_window_s: int,
    idle_seconds: Mapping[str, int] | None = None,
    jobs_per_host: int = 1,
    max_hosts: int | None = None,
) -> WarmPoolPlan:
    """Plan one scaling step.

    ``idle_seconds`` maps host id to seconds idle. Scale-up is chosen when the
    queue needs more hosts than are hot (at least ``min_hot``, capped by
    ``max_hosts``). Otherwise hosts idle for at least ``idle_window_s`` are
    retired, longest idle first (ties by id), never dropping below the larger of
    ``min_hot`` and the hosts needed for the queue.
    """
    queue_depth = _check_int("queue_depth", queue_depth)
    hot_hosts = _check_int("hot_hosts", hot_hosts)
    min_hot = _check_int("min_hot", min_hot)
    idle_window_s = _check_int("idle_window_s", idle_window_s)
    jobs_per_host = _check_int("jobs_per_host", jobs_per_host, 1)
    if max_hosts is not None:
        max_hosts = _check_int("max_hosts", max_hosts)
        if max_hosts < min_hot:
            raise ValueError("max_hosts must be >= min_hot")
    idle = dict(idle_seconds or {})
    for host, secs in idle.items():
        if not isinstance(host, str) or not host:
            raise ValueError("host ids must be non-empty strings")
        _check_int(f"idle_seconds[{host!r}]", secs)
    if len(idle) > hot_hosts:
        raise ValueError("idle_seconds lists more hosts than hot_hosts")

    needed = -(-queue_depth // jobs_per_host)
    target = max(min_hot, needed)
    if max_hosts is not None:
        target = min(target, max_hosts)

    if target > hot_hosts:
        return WarmPoolPlan(SCALE_UP, target - hot_hosts, target, ())

    excess = hot_hosts - target
    candidates = sorted(
        (h for h, s in idle.items() if s >= idle_window_s),
        key=lambda h: (-idle[h], h),
    )
    retire = tuple(candidates[:excess])
    if retire:
        return WarmPoolPlan(SCALE_DOWN, len(retire), hot_hosts - len(retire), retire)
    return WarmPoolPlan(NONE, 0, hot_hosts, ())


def plan_pools(pools: Sequence[Mapping[str, object]]) -> dict[str, WarmPoolPlan]:
    """Plan several pools (e.g. "public repo" and "private repo"), keyed by name."""
    out: dict[str, WarmPoolPlan] = {}
    for pool in pools:
        name = pool.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("pool name must be a non-empty string")
        if name in out:
            raise ValueError(f"duplicate pool name: {name}")
        kwargs = {k: v for k, v in pool.items() if k != "name"}
        out[name] = plan_warm_pool(**kwargs)  # type: ignore[arg-type]
    return dict(sorted(out.items()))
