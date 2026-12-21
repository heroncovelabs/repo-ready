"""Bittensor subnet tempo boundary calculator.

Pure, deterministic helpers that map a block height to its epoch, find epoch
boundaries, and derive commit windows and reveal deadlines for commit-reveal.

Model: a subnet with ``tempo`` runs an epoch every ``tempo + 1`` blocks and the
schedule is offset by the subnet id, so an epoch ends on every block ``b`` where
``(b + netuid + 1) % (tempo + 1) == 0``.  The epoch index of a block is
``(block + netuid + 1) // (tempo + 1)``.  A commit made in epoch ``e`` is
revealable during epoch ``e + reveal_period``.

Blocks, tempo and reveal period are plain integers; all inputs are validated
and :class:`TempoError` is raised for invalid values.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "CommitWindow",
    "EpochBounds",
    "TempoError",
    "blocks_until_next_epoch",
    "commit_window",
    "epoch_bounds",
    "epoch_index",
    "is_epoch_boundary",
    "reveal_deadline",
]

_MAX_NETUID = 65535
_MAX_TEMPO = 65535


class TempoError(ValueError):
    """Raised when a tempo calculation receives an invalid input."""


@dataclass(frozen=True)
class EpochBounds:
    """Inclusive block range of one epoch."""

    index: int
    first_block: int
    last_block: int

    @property
    def length(self) -> int:
        return self.last_block - self.first_block + 1


@dataclass(frozen=True)
class CommitWindow:
    """Commit block, its epoch, and the epoch in which reveal is allowed."""

    commit_block: int
    commit_epoch: int
    reveal_epoch: int
    reveal_first_block: int
    reveal_last_block: int


def _int(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TempoError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise TempoError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate(block: int, netuid: int, tempo: int) -> None:
    _int("block", block, 0)
    if _int("netuid", netuid, 0) > _MAX_NETUID:
        raise TempoError(f"netuid must be <= {_MAX_NETUID}, got {netuid}")
    if _int("tempo", tempo, 1) > _MAX_TEMPO:
        raise TempoError(f"tempo must be <= {_MAX_TEMPO}, got {tempo}")


def epoch_index(block: int, netuid: int, tempo: int) -> int:
    """Return the epoch index containing ``block``."""
    _validate(block, netuid, tempo)
    return (block + netuid + 1) // (tempo + 1)


def blocks_until_next_epoch(block: int, netuid: int, tempo: int) -> int:
    """Return blocks remaining until the epoch boundary block (0 on it)."""
    _validate(block, netuid, tempo)
    return tempo - (block + netuid + 1) % (tempo + 1)


def is_epoch_boundary(block: int, netuid: int, tempo: int) -> bool:
    """Return True when ``block`` is the last block of its epoch."""
    return blocks_until_next_epoch(block, netuid, tempo) == 0


def epoch_bounds(block: int, netuid: int, tempo: int) -> EpochBounds:
    """Return the inclusive block range of the epoch containing ``block``.

    The first epoch is truncated at block 0.
    """
    index = epoch_index(block, netuid, tempo)
    period = tempo + 1
    first = max(index * period - netuid - 1, 0)
    last = (index + 1) * period - netuid - 2
    return EpochBounds(index=index, first_block=first, last_block=last)


def commit_window(
    commit_block: int, netuid: int, tempo: int, reveal_period: int = 1
) -> CommitWindow:
    """Return the reveal window for a commit made at ``commit_block``."""
    _validate(commit_block, netuid, tempo)
    _int("reveal_period", reveal_period, 1)
    commit_epoch = epoch_index(commit_block, netuid, tempo)
    reveal_epoch = commit_epoch + reveal_period
    period = tempo + 1
    return CommitWindow(
        commit_block=commit_block,
        commit_epoch=commit_epoch,
        reveal_epoch=reveal_epoch,
        reveal_first_block=reveal_epoch * period - netuid - 1,
        reveal_last_block=(reveal_epoch + 1) * period - netuid - 2,
    )


def reveal_deadline(
    commit_block: int, netuid: int, tempo: int, reveal_period: int = 1
) -> int:
    """Return the last block at which a commit can still be revealed."""
    return commit_window(commit_block, netuid, tempo, reveal_period).reveal_last_block
