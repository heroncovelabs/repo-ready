"""Deterministic exponential backoff schedules with seeded jitter and caps.

A :class:`BackoffPolicy` describes how long to wait before each retry:
``base * factor ** attempt``, clamped to ``max_delay``, then optionally shrunk
by a jitter fraction drawn from a seeded hash.  The same policy, attempt and
seed always produce the same delay, so schedules can be asserted exactly in
tests and reproduced in logs.

Jitter only ever shortens a delay: with ``jitter=j`` and a uniform draw ``u``
in ``[0, 1)`` the delay is ``capped * (1 - j * u)``.  Consequently every delay
lies in ``(0, max_delay]`` regardless of the jitter value.

Invalid input raises :class:`RetryScheduleError` (a :class:`ValueError`).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

_DRAW_BYTES = 7
_UNIT_DENOMINATOR = 2 ** (8 * _DRAW_BYTES)


class RetryScheduleError(ValueError):
    """Raised for invalid backoff parameters or attempt numbers."""


def _require_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise RetryScheduleError(f"{name} must be finite, got {value!r}")
    return result


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryScheduleError(f"{name} must be an integer, got {value!r}")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Parameters for an exponential backoff schedule.

    * ``base`` -- delay in seconds before the first retry (attempt 0); must be > 0.
    * ``factor`` -- multiplier applied per attempt; must be >= 1.
    * ``max_delay`` -- hard cap in seconds; must be > 0.
    * ``jitter`` -- fraction in ``[0, 1]`` of the capped delay that may be
      removed at random; ``0`` disables jitter.
    * ``seed`` -- integer seeding the jitter draws.
    """

    base: float
    factor: float = 2.0
    max_delay: float = 60.0
    jitter: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        base = _require_real("base", self.base)
        factor = _require_real("factor", self.factor)
        max_delay = _require_real("max_delay", self.max_delay)
        jitter = _require_real("jitter", self.jitter)
        seed = _require_int("seed", self.seed)
        if base <= 0:
            raise RetryScheduleError(f"base must be > 0, got {self.base!r}")
        if factor < 1:
            raise RetryScheduleError(f"factor must be >= 1, got {self.factor!r}")
        if max_delay <= 0:
            raise RetryScheduleError(f"max_delay must be > 0, got {self.max_delay!r}")
        if not 0 <= jitter <= 1:
            raise RetryScheduleError(f"jitter must be within [0, 1], got {self.jitter!r}")
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "factor", factor)
        object.__setattr__(self, "max_delay", max_delay)
        object.__setattr__(self, "jitter", jitter)
        object.__setattr__(self, "seed", seed)


def _unit_draw(seed: int, attempt: int) -> float:
    """Return a deterministic value in ``[0, 1)`` for ``(seed, attempt)``."""
    digest = hashlib.sha256(f"{seed}:{attempt}".encode("ascii")).digest()
    return int.from_bytes(digest[:_DRAW_BYTES], "big") / _UNIT_DENOMINATOR


def capped_delay(policy: BackoffPolicy, attempt: int) -> float:
    """Return the un-jittered delay for ``attempt``, clamped to ``max_delay``.

    ``attempt`` is zero-based and must be a non-negative integer.
    """
    index = _require_int("attempt", attempt)
    if index < 0:
        raise RetryScheduleError(f"attempt must be >= 0, got {attempt!r}")
    try:
        raw = policy.base * policy.factor**index
    except OverflowError:
        raw = math.inf
    return min(raw, policy.max_delay)


def delay_for_attempt(policy: BackoffPolicy, attempt: int) -> float:
    """Return the jittered delay in seconds for a zero-based ``attempt``.

    The result is deterministic for a given policy and attempt and always
    satisfies ``0 < delay <= policy.max_delay``.
    """
    capped = capped_delay(policy, attempt)
    if policy.jitter == 0:
        return capped
    draw = _unit_draw(policy.seed, attempt)
    return capped * (1 - policy.jitter * draw)


def schedule(policy: BackoffPolicy, retries: int) -> tuple[float, ...]:
    """Return the delays for the first ``retries`` retries, in order.

    ``retries`` must be a non-negative integer; ``0`` yields an empty tuple.
    """
    count = _require_int("retries", retries)
    if count < 0:
        raise RetryScheduleError(f"retries must be >= 0, got {retries!r}")
    return tuple(delay_for_attempt(policy, attempt) for attempt in range(count))
