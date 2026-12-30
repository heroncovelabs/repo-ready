"""Deterministic multi-key token bucket rate limiter (variant d30a-091).

Pure standard library.  All time is an integer number of milliseconds supplied
by the caller (there is no hidden clock), and all token arithmetic is integer
arithmetic, so the same inputs always give the same decisions and wait times.

Model
-----
- :class:`BucketPolicy` sets the *burst ceiling* ``capacity`` (the most tokens
  a bucket can hold, and the largest cost that can ever be granted) and the
  refill rate ``refill_tokens`` per ``refill_period_ms``.
- Each key starts full.  Tokens accrue continuously at
  ``refill_tokens / refill_period_ms`` and are capped at ``capacity``.
  Fractional progress is carried exactly between calls, so refill never loses
  or invents tokens however the calls are spaced.
- :func:`refill` and :func:`wait_time_ms` are pure functions over
  :class:`BucketState`.  :class:`MultiKeyTokenBucket` keeps one state per key.

Wait-time estimates return ``0`` when a request can be granted now, a positive
number of milliseconds otherwise, or ``None`` when the cost exceeds the burst
ceiling and can never be granted.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "AcquireResult",
    "BatchRequest",
    "BucketPolicy",
    "BucketState",
    "KeySnapshot",
    "MultiKeyTokenBucket",
    "acquire",
    "refill",
    "wait_time_ms",
]


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty str")
    return key


@dataclass(frozen=True)
class BucketPolicy:
    """Burst ceiling and refill rate shared by every key of a bucket.

    ``capacity``: maximum tokens held; also the largest grantable cost.
    ``refill_tokens``: tokens added per ``refill_period_ms``.
    ``refill_period_ms``: length of the refill period in milliseconds.
    """

    capacity: int
    refill_tokens: int
    refill_period_ms: int

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, 1)
        _require_int("refill_tokens", self.refill_tokens, 1)
        _require_int("refill_period_ms", self.refill_period_ms, 1)


@dataclass(frozen=True)
class BucketState:
    """State of one bucket at ``updated_ms``.

    ``tokens`` is in ``[0, capacity]``.  ``carry`` holds refill progress in
    units of ``token * ms`` that has not yet produced a whole token; it lies in
    ``[0, refill_period_ms)`` and is always 0 when the bucket is full.
    """

    tokens: int
    carry: int
    updated_ms: int

    def __post_init__(self) -> None:
        _require_int("tokens", self.tokens, 0)
        _require_int("carry", self.carry, 0)
        _require_int("updated_ms", self.updated_ms, 0)


def _check_now(now_ms: object, updated_ms: int) -> int:
    now = _require_int("now_ms", now_ms, 0)
    if now < updated_ms:
        raise ValueError(f"now_ms {now} is earlier than last update {updated_ms}")
    return now


def _check_cost(cost: object) -> int:
    return _require_int("cost", cost, 1)


def _check_policy(policy: object) -> BucketPolicy:
    if not isinstance(policy, BucketPolicy):
        raise TypeError(f"policy must be a BucketPolicy, got {type(policy).__name__}")
    return policy


def _check_state(state: object) -> BucketState:
    if not isinstance(state, BucketState):
        raise TypeError(f"state must be a BucketState, got {type(state).__name__}")
    return state


def _initial_state(policy: BucketPolicy, now_ms: int) -> BucketState:
    return BucketState(tokens=policy.capacity, carry=0, updated_ms=now_ms)


def refill(state: BucketState, policy: BucketPolicy, now_ms: int) -> BucketState:
    """Return ``state`` advanced to ``now_ms`` (pure; ``state`` is not changed)."""
    _check_state(state)
    _check_policy(policy)
    now = _check_now(now_ms, state.updated_ms)
    if state.tokens >= policy.capacity:
        return BucketState(tokens=policy.capacity, carry=0, updated_ms=now)
    elapsed = now - state.updated_ms
    progress = state.carry + elapsed * policy.refill_tokens
    added, carry = divmod(progress, policy.refill_period_ms)
    total = state.tokens + added
    if total >= policy.capacity:
        return BucketState(tokens=policy.capacity, carry=0, updated_ms=now)
    return BucketState(tokens=total, carry=carry, updated_ms=now)


def wait_time_ms(
    state: BucketState, policy: BucketPolicy, cost: int, now_ms: int
) -> int | None:
    """Milliseconds from ``now_ms`` until ``cost`` tokens can be taken.

    Returns ``0`` if available now and ``None`` if ``cost`` exceeds the burst
    ceiling (it can never be granted).  Pure; does not change ``state``.
    """
    current = refill(state, policy, now_ms)
    need = _check_cost(cost)
    if need > policy.capacity:
        return None
    if current.tokens >= need:
        return 0
    deficit_units = (need - current.tokens) * policy.refill_period_ms - current.carry
    # Ceiling division: the earliest whole millisecond with enough credit.
    return -(-deficit_units // policy.refill_tokens)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``allowed``: whether the tokens were taken.
    ``state``: the bucket state after the attempt (refilled to ``now_ms``).
    ``retry_after_ms``: ``0`` if allowed, otherwise the wait estimate, or
    ``None`` if the cost exceeds the burst ceiling.
    """

    allowed: bool
    state: BucketState
    retry_after_ms: int | None


def acquire(
    state: BucketState, policy: BucketPolicy, cost: int, now_ms: int
) -> AcquireResult:
    """Try to take ``cost`` tokens at ``now_ms``.  Pure; returns a new state."""
    current = refill(state, policy, now_ms)
    need = _check_cost(cost)
    if need > policy.capacity:
        return AcquireResult(allowed=False, state=current, retry_after_ms=None)
    if current.tokens >= need:
        taken = BucketState(
            tokens=current.tokens - need,
            carry=current.carry,
            updated_ms=current.updated_ms,
        )
        return AcquireResult(allowed=True, state=taken, retry_after_ms=0)
    retry = wait_time_ms(current, policy, need, current.updated_ms)
    return AcquireResult(allowed=False, state=current, retry_after_ms=retry)


@dataclass(frozen=True)
class KeySnapshot:
    """Read-only view of one key, refilled to the snapshot time."""

    key: str
    tokens: int
    updated_ms: int


@dataclass(frozen=True)
class BatchRequest:
    """One ``(key, cost)`` request in a batch."""

    key: str
    cost: int

    def __post_init__(self) -> None:
        _require_key(self.key)
        _check_cost(self.cost)


@dataclass
class MultiKeyTokenBucket:
    """Token bucket with independent state per key, all sharing one policy.

    Keys are created lazily, full.  Each key's clock is independent, but a
    key may not be moved backwards in time.  Snapshots and batch results are
    ordered by key (snapshots) or by request position (batches), so output is
    deterministic.
    """

    policy: BucketPolicy
    _states: dict[str, BucketState] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        _check_policy(self.policy)

    def _state_for(self, key: str, now_ms: int) -> BucketState:
        state = self._states.get(key)
        if state is None:
            return _initial_state(self.policy, now_ms)
        return state

    def try_acquire(self, key: str, cost: int, now_ms: int) -> AcquireResult:
        """Attempt to take ``cost`` tokens for ``key`` at ``now_ms``."""
        _require_key(key)
        _check_cost(cost)
        _require_int("now_ms", now_ms, 0)
        state = self._state_for(key, now_ms)
        result = acquire(state, self.policy, cost, now_ms)
        self._states[key] = result.state
        return result

    def wait_time_ms(self, key: str, cost: int, now_ms: int) -> int | None:
        """Wait estimate for ``cost`` tokens for ``key``; does not consume."""
        _require_key(key)
        _check_cost(cost)
        _require_int("now_ms", now_ms, 0)
        state = self._state_for(key, now_ms)
        return wait_time_ms(state, self.policy, cost, now_ms)

    def try_acquire_batch(
        self, requests: Iterable[BatchRequest | tuple[str, int]], now_ms: int
    ) -> tuple[tuple[str, AcquireResult], ...]:
        """Process requests in order at ``now_ms``.

        Each record is a :class:`BatchRequest` or a ``(key, cost)`` pair.
        Records are validated before any is applied, so a malformed record
        leaves the buckets unchanged.
        """
        if isinstance(requests, (str, bytes, Mapping)):
            raise TypeError("requests must be an iterable of records, not a string or mapping")
        parsed: list[BatchRequest] = []
        for index, record in enumerate(requests):
            if isinstance(record, BatchRequest):
                parsed.append(record)
            elif isinstance(record, tuple) and len(record) == 2:
                try:
                    parsed.append(BatchRequest(key=record[0], cost=record[1]))
                except (TypeError, ValueError) as exc:
                    raise type(exc)(f"request {index}: {exc}") from None
            else:
                raise TypeError(
                    f"request {index} must be a BatchRequest or a (key, cost) tuple"
                )
        _require_int("now_ms", now_ms, 0)
        for request in parsed:
            state = self._states.get(request.key)
            if state is not None and now_ms < state.updated_ms:
                raise ValueError(
                    f"now_ms {now_ms} is earlier than last update {state.updated_ms} "
                    f"for key {request.key!r}"
                )
        results: list[tuple[str, AcquireResult]] = []
        for request in parsed:
            results.append((request.key, self.try_acquire(request.key, request.cost, now_ms)))
        return tuple(results)

    def snapshot(self, now_ms: int) -> tuple[KeySnapshot, ...]:
        """Refilled view of every known key at ``now_ms``, sorted by key."""
        _require_int("now_ms", now_ms, 0)
        views: list[KeySnapshot] = []
        for key in sorted(self._states):
            current = refill(self._states[key], self.policy, now_ms)
            views.append(KeySnapshot(key=key, tokens=current.tokens, updated_ms=current.updated_ms))
        return tuple(views)

    def keys(self) -> tuple[str, ...]:
        """Known keys in sorted order."""
        return tuple(sorted(self._states))
