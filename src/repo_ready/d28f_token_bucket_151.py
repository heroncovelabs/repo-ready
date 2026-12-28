"""Deterministic multi-key token bucket rate limiter (variant d28f-151).

Pure standard library.  The module never reads a clock: every call takes the
time, in seconds, from the caller.  Each key owns a bucket that starts full,
holds at most ``capacity`` tokens (the burst ceiling) and regains
``refill_rate`` tokens per second.

Arithmetic is exact (:class:`fractions.Fraction`), reading a float as the
decimal that ``repr`` prints, so ten refills of ``0.1`` make one token.
Reported token counts are rounded down and reported waits are rounded up.

A request costing more than ``capacity`` can never be granted: it is denied
and its wait is ``None``.  Time may not run backwards for a key.  Every
invalid input raises :class:`TokenBucketError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "BucketConfig",
    "BucketState",
    "Decision",
    "Request",
    "TokenBucketError",
    "TokenBucketLimiter",
    "refill_tokens",
]

_REQUIRED_FIELDS = frozenset({"key", "at"})
_RECORD_FIELDS = _REQUIRED_FIELDS | {"cost"}


class TokenBucketError(ValueError):
    """Raised for any invalid configuration, request or argument."""


def _number(value: object, field: str, *, positive: bool = False) -> Fraction:
    """Return ``value`` exactly; it must be finite and non-negative (or positive)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TokenBucketError(f"{field} must be an int or float, got {type(value).__name__}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise TokenBucketError(f"{field} must be a finite number")
    if value < 0 or (positive and value == 0):
        bound = "greater than 0" if positive else "0 or more"
        raise TokenBucketError(f"{field} must be {bound}, got {value!r}")
    if isinstance(value, int):
        return Fraction(int(value))
    return Fraction(float.__repr__(value))


def _key(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TokenBucketError(f"key must be a non-blank string, got {value!r}")
    return value


def _round_down(value: Fraction) -> float:
    result = float(value)
    while Fraction(repr(result)) > value:
        result = math.nextafter(result, -math.inf)
    return result


def _round_up(value: Fraction) -> float:
    result = float(value)
    while Fraction(repr(result)) < value:
        result = math.nextafter(result, math.inf)
    return result


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill speed (tokens per second) of a bucket."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        capacity = _number(self.capacity, "capacity", positive=True)
        rate = _number(self.refill_rate, "refill_rate", positive=True)
        try:
            float(capacity / rate)
        except OverflowError:
            raise TokenBucketError("capacity / refill_rate is too large") from None


@dataclass(frozen=True)
class Request:
    """A request for ``cost`` tokens from the bucket of ``key`` at time ``at``."""

    key: str
    at: float
    cost: float = 1

    def __post_init__(self) -> None:
        _key(self.key)
        _number(self.at, "at")
        _number(self.cost, "cost", positive=True)


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after`` is ``0.0`` when allowed, the seconds until the cost is
    available when denied, and ``None`` when the cost exceeds the capacity.
    """

    key: str
    at: float
    cost: float
    allowed: bool
    remaining: float
    retry_after: float | None


@dataclass(frozen=True)
class BucketState:
    """Tokens held by the bucket of ``key`` as of time ``updated_at``."""

    key: str
    tokens: float
    updated_at: float


def _refill(config: BucketConfig, tokens: Fraction, elapsed: Fraction) -> Fraction:
    rate = _number(config.refill_rate, "refill_rate", positive=True)
    capacity = _number(config.capacity, "capacity", positive=True)
    return min(capacity, tokens + elapsed * rate)


def _wait(config: BucketConfig, tokens: Fraction, cost: Fraction) -> float | None:
    if cost > _number(config.capacity, "capacity"):
        return None
    if cost <= tokens:
        return 0.0
    return _round_up((cost - tokens) / _number(config.refill_rate, "refill_rate"))


def refill_tokens(config: BucketConfig, tokens: float, elapsed: float) -> float:
    """Return the tokens held ``elapsed`` seconds after holding ``tokens``."""
    if not isinstance(config, BucketConfig):
        raise TokenBucketError("config must be a BucketConfig")
    held = _number(tokens, "tokens")
    if held > _number(config.capacity, "capacity"):
        raise TokenBucketError(f"tokens exceeds capacity: {tokens!r}")
    return _round_down(_refill(config, held, _number(elapsed, "elapsed")))


def _request(record: object) -> Request:
    if isinstance(record, Request):
        return record
    if not isinstance(record, Mapping):
        raise TokenBucketError(f"record must be a Request or a mapping, got {type(record).__name__}")
    fields = set(record)
    if not _REQUIRED_FIELDS <= fields <= _RECORD_FIELDS:
        raise TokenBucketError(
            f"record needs 'key' and 'at', optionally 'cost'; got {sorted(map(repr, fields))}"
        )
    return Request(**record)


class TokenBucketLimiter:
    """Independent token buckets per key.

    A key uses its entry in ``overrides``, else ``default``.  A key with
    neither is an error.
    """

    def __init__(
        self,
        default: BucketConfig | None = None,
        *,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if default is not None and not isinstance(default, BucketConfig):
            raise TokenBucketError("default must be a BucketConfig or None")
        if overrides is not None and not isinstance(overrides, Mapping):
            raise TokenBucketError("overrides must be a mapping or None")
        self._default = default
        self._overrides = dict(overrides or {})
        for key, config in self._overrides.items():
            _key(key)
            if not isinstance(config, BucketConfig):
                raise TokenBucketError(f"override for {key!r} must be a BucketConfig")
        # key -> (tokens, updated_at), both exact
        self._buckets: dict[str, tuple[Fraction, Fraction]] = {}

    def _config(self, key: str) -> BucketConfig:
        config = self._overrides.get(key, self._default)
        if config is None:
            raise TokenBucketError(f"no bucket config for key {key!r}")
        return config

    def _tokens_at(self, key: str, now: Fraction) -> Fraction:
        """Return the tokens of ``key`` at ``now`` without changing any state."""
        config = self._config(key)
        if key not in self._buckets:
            return _number(config.capacity, "capacity")
        tokens, updated = self._buckets[key]
        if now < updated:
            raise TokenBucketError(f"time went backwards for key {key!r}")
        return _refill(config, tokens, now - updated)

    def _apply(self, request: Request) -> Decision:
        now = _number(request.at, "at")
        cost = _number(request.cost, "cost", positive=True)
        tokens = self._tokens_at(request.key, now)
        allowed = cost <= tokens
        wait = 0.0 if allowed else _wait(self._config(request.key), tokens, cost)
        if allowed:
            tokens -= cost
        self._buckets[request.key] = (tokens, now)
        return Decision(
            key=request.key,
            at=request.at,
            cost=request.cost,
            allowed=allowed,
            remaining=_round_down(tokens),
            retry_after=wait,
        )

    def acquire(self, key: str, *, at: float, cost: float = 1) -> Decision:
        """Take ``cost`` tokens if they are all available; a denial takes none."""
        return self._apply(Request(key=key, at=at, cost=cost))

    def available(self, key: str, *, at: float) -> float:
        """Return the tokens ``key`` would hold at ``at``; changes nothing."""
        return _round_down(self._tokens_at(_key(key), _number(at, "at")))

    def wait_time(self, key: str, *, at: float, cost: float = 1) -> float | None:
        """Estimate the seconds from ``at`` until ``cost`` is available; changes nothing."""
        needed = _number(cost, "cost", positive=True)
        tokens = self._tokens_at(_key(key), _number(at, "at"))
        return _wait(self._config(key), tokens, needed)

    def process(self, records: Iterable[Request | Mapping[str, object]]) -> list[Decision]:
        """Apply a batch and return the decisions in the order applied.

        Records are applied by time, then key; ties keep their input order.
        The whole batch is validated first, so an invalid record leaves every
        bucket unchanged.
        """
        if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
            raise TokenBucketError("records must be an iterable of requests")
        requests = sorted(
            (_request(r) for r in records), key=lambda r: (_number(r.at, "at"), r.key)
        )
        for request in requests:
            # Raises for an unknown key or a time before the bucket's last update.
            self._tokens_at(request.key, _number(request.at, "at"))
        return [self._apply(request) for request in requests]

    def snapshot(self) -> list[BucketState]:
        """Return the state of every used bucket, ordered by key."""
        return [
            BucketState(key, _round_down(tokens), float(updated))
            for key, (tokens, updated) in sorted(self._buckets.items())
        ]
