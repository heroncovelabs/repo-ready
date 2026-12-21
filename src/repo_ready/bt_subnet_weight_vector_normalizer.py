"""Normalize nonnegative miner reward weights into exact u16 chain weight vectors.

Subnet validators score miners with arbitrary nonnegative rewards, but the
chain expects a vector of ``u16`` weights.  :func:`normalize_weights` scales the
rewards so that the emitted integers sum to *exactly* ``target_sum`` (by default
``65535``, the ``u16`` maximum) using the largest-remainder method on exact
:class:`fractions.Fraction` arithmetic, so the result never depends on float
rounding.

Tie-breaking is deterministic: leftover units go to the entries with the
largest fractional remainder, and equal remainders are resolved in favour of
the lower uid.  The output is always ordered by ascending uid, regardless of
the input order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Union

U16_MAX = 65535

Weight = Union[int, float, Fraction, Decimal]


class WeightNormalizationError(ValueError):
    """Raised when uids, rewards or the target sum are invalid."""


@dataclass(frozen=True)
class WeightVector:
    """A normalized chain weight vector ordered by ascending uid."""

    uids: tuple[int, ...]
    weights: tuple[int, ...]

    @property
    def total(self) -> int:
        """Sum of all ``u16`` weights in the vector."""
        return sum(self.weights)

    def as_dict(self) -> dict[int, int]:
        """Return the vector as a ``uid -> weight`` mapping."""
        return dict(zip(self.uids, self.weights))


def _check_uid(uid: object) -> int:
    if isinstance(uid, bool) or not isinstance(uid, int):
        raise WeightNormalizationError(f"uid must be an int, got {uid!r}")
    if not 0 <= uid <= U16_MAX:
        raise WeightNormalizationError(f"uid {uid} is outside the u16 range")
    return uid


def _to_fraction(uid: int, weight: object) -> Fraction:
    if isinstance(weight, bool) or not isinstance(
        weight, (int, float, Fraction, Decimal)
    ):
        raise WeightNormalizationError(
            f"weight for uid {uid} must be a number, got {weight!r}"
        )
    if isinstance(weight, float) and not math.isfinite(weight):
        raise WeightNormalizationError(f"weight for uid {uid} must be finite")
    if isinstance(weight, Decimal) and not weight.is_finite():
        raise WeightNormalizationError(f"weight for uid {uid} must be finite")
    value = Fraction(weight)
    if value < 0:
        raise WeightNormalizationError(
            f"weight for uid {uid} must be nonnegative, got {weight!r}"
        )
    return value


def _collect(
    rewards: Mapping[int, Weight] | Iterable[tuple[int, Weight]],
) -> dict[int, Fraction]:
    pairs = rewards.items() if isinstance(rewards, Mapping) else rewards
    collected: dict[int, Fraction] = {}
    for pair in pairs:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise WeightNormalizationError(
                f"reward entries must be (uid, weight) pairs, got {pair!r}"
            )
        uid = _check_uid(pair[0])
        if uid in collected:
            raise WeightNormalizationError(f"duplicate uid {uid}")
        collected[uid] = _to_fraction(uid, pair[1])
    return collected


def normalize_weights(
    rewards: Mapping[int, Weight] | Iterable[tuple[int, Weight]],
    target_sum: int = U16_MAX,
) -> WeightVector:
    """Scale nonnegative rewards into ``u16`` weights summing to ``target_sum``.

    ``rewards`` is either a ``uid -> reward`` mapping or an iterable of
    ``(uid, reward)`` pairs.  Every input uid appears in the result, including
    those whose weight rounds to zero.

    Raises :class:`WeightNormalizationError` for an empty input, non-integer
    or out-of-range uids, duplicate uids, non-numeric, negative or non-finite
    rewards, rewards that are all zero, or a ``target_sum`` outside
    ``1..65535``.
    """
    if (
        isinstance(target_sum, bool)
        or not isinstance(target_sum, int)
        or not 1 <= target_sum <= U16_MAX
    ):
        raise WeightNormalizationError(
            f"target_sum must be an int in 1..{U16_MAX}, got {target_sum!r}"
        )
    collected = _collect(rewards)
    if not collected:
        raise WeightNormalizationError("rewards must not be empty")
    total = sum(collected.values(), Fraction(0))
    if total == 0:
        raise WeightNormalizationError("rewards must not all be zero")

    uids = sorted(collected)
    scaled = {uid: collected[uid] * target_sum / total for uid in uids}
    weights = {uid: math.floor(scaled[uid]) for uid in uids}
    leftover = target_sum - sum(weights.values())
    by_remainder = sorted(uids, key=lambda uid: (-(scaled[uid] - weights[uid]), uid))
    for uid in by_remainder[:leftover]:
        weights[uid] += 1

    return WeightVector(
        uids=tuple(uids),
        weights=tuple(weights[uid] for uid in uids),
    )
