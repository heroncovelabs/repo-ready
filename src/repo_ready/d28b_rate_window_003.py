"""Deterministic token-bucket and fixed-window rate limiter evaluators.

Pure standard library and integer arithmetic only, so results never depend on
floating point rounding or the wall clock.  Both evaluators take a limiter
configuration and a sequence of :class:`RateRequest` items and replay them
against per-key limiter state, returning one :class:`RateDecision` per request.

Requests are evaluated in timestamp order; requests sharing a timestamp keep
their input order, so the output is deterministic for any input.  Each key has
independent state that starts fresh (a full bucket, an empty window) at the
key's first request.

- :func:`evaluate_token_bucket`: a bucket holds up to ``capacity`` tokens and
  gains ``refill_tokens`` every whole ``refill_interval_ms`` elapsed.
- :func:`evaluate_fixed_window`: at most ``limit`` cost units are admitted per
  key in each aligned window ``[n * window_ms, (n + 1) * window_ms)``.

A denied request consumes nothing.  Invalid configurations or requests raise
:class:`TypeError` (wrong type) or :class:`ValueError` (bad value).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "FixedWindowConfig",
    "RateDecision",
    "RateRequest",
    "TokenBucketConfig",
    "evaluate_fixed_window",
    "evaluate_token_bucket",
]


def _require_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


@dataclass(frozen=True)
class RateRequest:
    """A request for ``cost`` units by ``key`` at ``timestamp_ms``."""

    key: str
    timestamp_ms: int
    cost: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"key must be a str, got {type(self.key).__name__}")
        if not self.key.strip():
            raise ValueError("key must be a non-empty string")
        _require_int("timestamp_ms", self.timestamp_ms, 0)
        _require_int("cost", self.cost, 1)


@dataclass(frozen=True)
class TokenBucketConfig:
    capacity: int
    refill_tokens: int
    refill_interval_ms: int

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, 1)
        _require_int("refill_tokens", self.refill_tokens, 1)
        _require_int("refill_interval_ms", self.refill_interval_ms, 1)


@dataclass(frozen=True)
class FixedWindowConfig:
    limit: int
    window_ms: int

    def __post_init__(self) -> None:
        _require_int("limit", self.limit, 1)
        _require_int("window_ms", self.window_ms, 1)


@dataclass(frozen=True)
class RateDecision:
    """Outcome of one request.

    ``remaining`` is the capacity left for the key after the decision, and
    ``retry_after_ms`` is how long a denied request must wait before the same
    cost would be admitted (``0`` when allowed).
    """

    key: str
    timestamp_ms: int
    cost: int
    allowed: bool
    remaining: int
    retry_after_ms: int


def _ordered(requests: Sequence[RateRequest], max_cost: int, limit_name: str) -> list[RateRequest]:
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence):
        raise TypeError("requests must be a sequence of RateRequest")
    for index, request in enumerate(requests):
        if not isinstance(request, RateRequest):
            raise TypeError(f"requests[{index}] must be a RateRequest, got {type(request).__name__}")
        if request.cost > max_cost:
            raise ValueError(
                f"requests[{index}] cost {request.cost} exceeds {limit_name} {max_cost}"
            )
    return sorted(requests, key=lambda request: request.timestamp_ms)


def evaluate_token_bucket(
    config: TokenBucketConfig, requests: Sequence[RateRequest]
) -> tuple[RateDecision, ...]:
    """Replay ``requests`` against per-key token buckets."""
    if not isinstance(config, TokenBucketConfig):
        raise TypeError("config must be a TokenBucketConfig")
    interval = config.refill_interval_ms
    # key -> (tokens, timestamp of the last whole refill interval)
    buckets: dict[str, tuple[int, int]] = {}
    decisions: list[RateDecision] = []
    for request in _ordered(requests, config.capacity, "capacity"):
        now = request.timestamp_ms
        tokens, anchor = buckets.get(request.key, (config.capacity, now))
        intervals = (now - anchor) // interval
        tokens = min(config.capacity, tokens + intervals * config.refill_tokens)
        anchor = now if tokens == config.capacity else anchor + intervals * interval
        if request.cost <= tokens:
            tokens -= request.cost
            retry_after = 0
        else:
            missing = request.cost - tokens
            intervals_needed = -(-missing // config.refill_tokens)
            retry_after = anchor + intervals_needed * interval - now
        buckets[request.key] = (tokens, anchor)
        decisions.append(
            RateDecision(
                key=request.key,
                timestamp_ms=now,
                cost=request.cost,
                allowed=retry_after == 0,
                remaining=tokens,
                retry_after_ms=retry_after,
            )
        )
    return tuple(decisions)


def evaluate_fixed_window(
    config: FixedWindowConfig, requests: Sequence[RateRequest]
) -> tuple[RateDecision, ...]:
    """Replay ``requests`` against per-key aligned fixed windows."""
    if not isinstance(config, FixedWindowConfig):
        raise TypeError("config must be a FixedWindowConfig")
    # key -> (window start, cost admitted in that window)
    windows: dict[str, tuple[int, int]] = {}
    decisions: list[RateDecision] = []
    for request in _ordered(requests, config.limit, "limit"):
        now = request.timestamp_ms
        window_start = now - now % config.window_ms
        start, used = windows.get(request.key, (window_start, 0))
        if start != window_start:
            used = 0
        allowed = used + request.cost <= config.limit
        if allowed:
            used += request.cost
        windows[request.key] = (window_start, used)
        decisions.append(
            RateDecision(
                key=request.key,
                timestamp_ms=now,
                cost=request.cost,
                allowed=allowed,
                remaining=config.limit - used,
                retry_after_ms=0 if allowed else window_start + config.window_ms - now,
            )
        )
    return tuple(decisions)
