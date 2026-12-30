"""Deterministic multi-key token bucket rate limiter (variant d30b-181).

Each key owns a bucket with a burst ceiling (``capacity``) that refills at
``refill_per_second`` tokens per second.  Time is never read from a clock:
every call takes an explicit ``now`` in seconds, so identical call sequences
always yield identical decisions.  Refill and wait-time math is done with
exact ``Fraction`` arithmetic and only converted to ``float`` on output, so
waiting exactly the reported time always makes the requested tokens available.

All invalid input raises ``ValueError``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

KEY_PATTERN = re.compile(r"[A-Za-z0-9_.:/-]{1,128}")
RECORD_FIELDS = frozenset({"key", "capacity", "refill_per_second"})


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate of one bucket."""

    capacity: float
    refill_per_second: float

    def __post_init__(self) -> None:
        _number("capacity", self.capacity, positive=True)
        _number("refill_per_second", self.refill_per_second, positive=True)


@dataclass(frozen=True)
class Decision:
    """Outcome of an acquire attempt; ``wait_seconds`` is 0 when allowed."""

    key: str
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


@dataclass(frozen=True)
class BucketSnapshot:
    """Token level of one bucket at a point in time."""

    key: str
    tokens: float
    capacity: float


def refill(tokens: float, capacity: float, refill_per_second: float, elapsed: float) -> float:
    """Return the token level after ``elapsed`` seconds, capped at ``capacity``."""
    cap = _number("capacity", capacity, positive=True)
    level = _number("tokens", tokens)
    if level > cap:
        raise ValueError("tokens must not exceed capacity")
    rate = _number("refill_per_second", refill_per_second, positive=True)
    return float(_refill(level, cap, rate, _number("elapsed", elapsed)))


def wait_seconds(tokens: float, cost: float, refill_per_second: float) -> float:
    """Return the seconds until ``tokens`` grows to at least ``cost``."""
    level = _number("tokens", tokens)
    amount = _number("cost", cost, positive=True)
    rate = _number("refill_per_second", refill_per_second, positive=True)
    return _ceil_float(_wait(level, amount, rate))


def parse_bucket_configs(records: Iterable[Mapping[str, object]]) -> dict[str, BucketConfig]:
    """Build configs from ``{"key", "capacity", "refill_per_second"}`` records.

    The result is ordered by key.  Missing or extra fields, invalid values and
    duplicate keys are rejected.  An empty iterable yields an empty dict.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise ValueError("records must be an iterable of mappings")
    configs: dict[str, BucketConfig] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping")
        fields = set(record)
        if fields != RECORD_FIELDS:
            missing = sorted(RECORD_FIELDS - fields, key=str)
            extra = sorted(fields - RECORD_FIELDS, key=str)
            raise ValueError(f"record {index} has missing fields {missing} or extra fields {extra}")
        key = _key(record["key"])
        if key in configs:
            raise ValueError(f"duplicate bucket key: {key!r}")
        configs[key] = BucketConfig(record["capacity"], record["refill_per_second"])
    return dict(sorted(configs.items()))


class TokenBucketLimiter:
    """Token buckets for a fixed set of keys sharing one explicit clock.

    Buckets start full at ``start``.  ``now`` must never go backwards.
    """

    def __init__(self, configs: Mapping[str, BucketConfig], start: float = 0) -> None:
        if not isinstance(configs, Mapping):
            raise ValueError("configs must be a mapping of key to BucketConfig")
        self._configs: dict[str, BucketConfig] = {}
        self._tokens: dict[str, Fraction] = {}
        for key in sorted(configs, key=str):
            config = configs[key]
            if not isinstance(config, BucketConfig):
                raise ValueError(f"config for {key!r} must be a BucketConfig")
            self._configs[_key(key)] = config
            self._tokens[key] = Fraction(config.capacity)
        self._now = _number("start", start)

    @property
    def keys(self) -> tuple[str, ...]:
        """Configured keys in sorted order."""
        return tuple(self._configs)

    def acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Take ``cost`` tokens from ``key`` if available, otherwise report the wait."""
        config, amount = self._prepare(key, now, cost)
        level = self._tokens[key]
        if level >= amount:
            level -= amount
            self._tokens[key] = level
            return Decision(key, True, float(level), 0.0)
        wait = _wait(level, amount, Fraction(config.refill_per_second))
        return Decision(key, False, float(level), _ceil_float(wait))

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Return the seconds until ``cost`` tokens are available for ``key``."""
        config, amount = self._prepare(key, now, cost)
        return _ceil_float(_wait(self._tokens[key], amount, Fraction(config.refill_per_second)))

    def tokens(self, key: str, now: float) -> float:
        """Return the current token level of ``key``."""
        self._advance(now)
        return float(self._tokens[self._lookup(key)])

    def snapshot(self, now: float) -> tuple[BucketSnapshot, ...]:
        """Return every bucket's level at ``now``, ordered by key."""
        self._advance(now)
        return tuple(
            BucketSnapshot(key, float(self._tokens[key]), float(config.capacity))
            for key, config in self._configs.items()
        )

    def _prepare(self, key: str, now: float, cost: float) -> tuple[BucketConfig, Fraction]:
        config = self._configs[self._lookup(key)]
        amount = _number("cost", cost, positive=True)
        if amount > Fraction(config.capacity):
            raise ValueError(f"cost {cost} exceeds capacity {config.capacity} of {key!r}")
        self._advance(now)
        return config, amount

    def _lookup(self, key: str) -> str:
        if _key(key) not in self._configs:
            raise ValueError(f"unknown bucket key: {key!r}")
        return key

    def _advance(self, now: float) -> None:
        moment = _number("now", now)
        if moment < self._now:
            raise ValueError(f"now {now} is earlier than the last observed time")
        elapsed = moment - self._now
        for key, config in self._configs.items():
            self._tokens[key] = _refill(
                self._tokens[key],
                Fraction(config.capacity),
                Fraction(config.refill_per_second),
                elapsed,
            )
        self._now = moment


def _refill(level: Fraction, capacity: Fraction, rate: Fraction, elapsed: Fraction) -> Fraction:
    return min(capacity, level + rate * elapsed)


def _wait(level: Fraction, cost: Fraction, rate: Fraction) -> Fraction:
    return max(Fraction(0), (cost - level) / rate)


def _ceil_float(value: Fraction) -> float:
    """Convert to the nearest float that is not below ``value``."""
    result = float(value)
    if Fraction(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def _number(name: str, value: object, *, positive: bool = False) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an int or float, got {value!r}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be finite, got {value!r}")
    if value < 0 or (positive and value == 0):
        bound = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
    return Fraction(value)


def _key(key: object) -> str:
    if not isinstance(key, str) or KEY_PATTERN.fullmatch(key) is None:
        raise ValueError(f"bucket key must match {KEY_PATTERN.pattern}, got {key!r}")
    return key
