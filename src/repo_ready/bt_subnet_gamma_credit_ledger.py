"""Track subnet Gamma credit mints, allocations and settled consumption.

The ledger records three kinds of entries, all amounts being whole credits:

1. ``mint``: credits enter the ledger, either once (``one_time``) or on a
   fixed schedule (``recurring``) of ``occurrences`` issues spaced
   ``interval`` periods apart;
2. ``allocation``: minted credits are reserved for a public repo or a
   private repo;
3. ``consumption``: a settled draw against one allocation.

Periods are non-negative integers and entries must be appended in
non-decreasing period order, so a balance computed for any period never
changes once that period has been recorded. Allocations can never exceed the
credits minted so far, and consumption can never exceed what remains on its
allocation. Every invalid input raises :class:`LedgerError` and leaves the
ledger unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

ONE_TIME = "one_time"
RECURRING = "recurring"
MINT_KINDS = frozenset({ONE_TIME, RECURRING})

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
VISIBILITIES = frozenset({PUBLIC_REPO, PRIVATE_REPO})

SIGN_OFF = "The Ormas team"


class LedgerError(ValueError):
    """Raised when an entry is malformed or would break a ledger invariant."""


@dataclass(frozen=True)
class Mint:
    """Credits issued once, or ``occurrences`` times every ``interval`` periods."""

    entry_id: str
    kind: str
    amount: int
    start_period: int
    interval: int
    occurrences: int

    def issue_periods(self) -> tuple[int, ...]:
        """Return every period in which this mint issues ``amount`` credits."""
        return tuple(
            self.start_period + index * self.interval
            for index in range(self.occurrences)
        )

    def issued_through(self, period: int) -> int:
        """Return the credits this mint has issued up to and including ``period``."""
        if period < self.start_period:
            return 0
        if self.kind == ONE_TIME:
            return self.amount
        issues = min(self.occurrences, (period - self.start_period) // self.interval + 1)
        return issues * self.amount

    @property
    def total(self) -> int:
        """Credits issued once the whole schedule has run."""
        return self.amount * self.occurrences


@dataclass(frozen=True)
class Allocation:
    """Credits reserved for one public repo or private repo."""

    entry_id: str
    repo: str
    visibility: str
    amount: int
    period: int


@dataclass(frozen=True)
class Consumption:
    """A settled draw of credits against one allocation."""

    entry_id: str
    allocation_id: str
    amount: int
    period: int


@dataclass(frozen=True)
class RepoBalance:
    """Allocated, consumed and remaining credits for one repository."""

    repo: str
    visibility: str
    allocated: int
    consumed: int

    @property
    def remaining(self) -> int:
        return self.allocated - self.consumed


@dataclass(frozen=True)
class LedgerSnapshot:
    """Ledger totals as of the end of ``period``."""

    period: int
    minted: int
    allocated: int
    consumed: int
    repos: tuple[RepoBalance, ...]

    @property
    def unallocated(self) -> int:
        return self.minted - self.allocated

    @property
    def outstanding(self) -> int:
        """Allocated credits not yet consumed."""
        return self.allocated - self.consumed


def _require_id(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LedgerError(f"{field} must be a non-empty string")
    return value.strip()


def _require_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LedgerError(f"{field} must be an integer")
    if value < minimum:
        raise LedgerError(f"{field} must be >= {minimum}, got {value}")
    return value


class GammaCreditLedger:
    """Append-only subnet Gamma credit ledger ordered by period."""

    def __init__(self) -> None:
        self._mints: dict[str, Mint] = {}
        self._allocations: dict[str, Allocation] = {}
        self._consumptions: dict[str, Consumption] = {}
        self._repo_visibility: dict[str, str] = {}
        self._last_period = 0

    @property
    def mints(self) -> tuple[Mint, ...]:
        return tuple(self._mints.values())

    @property
    def allocations(self) -> tuple[Allocation, ...]:
        return tuple(self._allocations.values())

    @property
    def consumptions(self) -> tuple[Consumption, ...]:
        return tuple(self._consumptions.values())

    def mint_one_time(self, entry_id: str, amount: int, period: int) -> Mint:
        """Record a single issue of ``amount`` credits at ``period``."""
        return self._add_mint(entry_id, ONE_TIME, amount, period, 0, 1)

    def mint_recurring(
        self,
        entry_id: str,
        amount: int,
        start_period: int,
        interval: int,
        occurrences: int,
    ) -> Mint:
        """Record ``occurrences`` issues of ``amount`` every ``interval`` periods."""
        interval = _require_int(interval, "interval", 1)
        occurrences = _require_int(occurrences, "occurrences", 1)
        return self._add_mint(
            entry_id, RECURRING, amount, start_period, interval, occurrences
        )

    def allocate(
        self, entry_id: str, repo: str, visibility: str, amount: int, period: int
    ) -> Allocation:
        """Reserve ``amount`` minted credits for a public repo or private repo."""
        entry_id = self._new_id(entry_id)
        repo = _require_id(repo, "repo")
        if visibility not in VISIBILITIES:
            raise LedgerError(
                f"visibility must be {PUBLIC_REPO!r} or {PRIVATE_REPO!r}, "
                f"got {visibility!r}"
            )
        known = self._repo_visibility.get(repo)
        if known is not None and known != visibility:
            raise LedgerError(f"repo {repo!r} is already tracked as a {known}")
        amount = _require_int(amount, "amount", 1)
        period = self._next_period(period)
        available = self.unallocated(period)
        if amount > available:
            raise LedgerError(
                f"allocation {entry_id!r} needs {amount} credits but only "
                f"{available} are unallocated at period {period}"
            )
        allocation = Allocation(entry_id, repo, visibility, amount, period)
        self._allocations[entry_id] = allocation
        self._repo_visibility[repo] = visibility
        self._last_period = period
        return allocation

    def consume(
        self, entry_id: str, allocation_id: str, amount: int, period: int
    ) -> Consumption:
        """Record a settled draw of ``amount`` credits against an allocation."""
        entry_id = self._new_id(entry_id)
        allocation_id = _require_id(allocation_id, "allocation_id")
        if allocation_id not in self._allocations:
            raise LedgerError(f"unknown allocation {allocation_id!r}")
        amount = _require_int(amount, "amount", 1)
        period = self._next_period(period)
        remaining = self.allocation_remaining(allocation_id)
        if amount > remaining:
            raise LedgerError(
                f"consumption {entry_id!r} needs {amount} credits but allocation "
                f"{allocation_id!r} has only {remaining} remaining"
            )
        consumption = Consumption(entry_id, allocation_id, amount, period)
        self._consumptions[entry_id] = consumption
        self._last_period = period
        return consumption

    def minted_through(self, period: int) -> int:
        period = _require_int(period, "period", 0)
        return sum(mint.issued_through(period) for mint in self._mints.values())

    def allocated_through(self, period: int) -> int:
        period = _require_int(period, "period", 0)
        return sum(a.amount for a in self._allocations.values() if a.period <= period)

    def consumed_through(self, period: int) -> int:
        period = _require_int(period, "period", 0)
        return sum(c.amount for c in self._consumptions.values() if c.period <= period)

    def unallocated(self, period: int) -> int:
        """Credits minted by ``period`` that are not yet reserved for any repo."""
        return self.minted_through(period) - self.allocated_through(period)

    def allocation_remaining(self, allocation_id: str) -> int:
        """Credits on an allocation not yet consumed by settled entries."""
        allocation = self._allocations.get(allocation_id)
        if allocation is None:
            raise LedgerError(f"unknown allocation {allocation_id!r}")
        consumed = sum(
            c.amount
            for c in self._consumptions.values()
            if c.allocation_id == allocation_id
        )
        return allocation.amount - consumed

    def snapshot(self, period: int) -> LedgerSnapshot:
        """Return totals and per-repo balances as of the end of ``period``."""
        period = _require_int(period, "period", 0)
        allocated: dict[str, int] = {}
        consumed: dict[str, int] = {}
        for allocation in self._allocations.values():
            if allocation.period <= period:
                allocated[allocation.repo] = (
                    allocated.get(allocation.repo, 0) + allocation.amount
                )
        for consumption in self._consumptions.values():
            if consumption.period <= period:
                repo = self._allocations[consumption.allocation_id].repo
                consumed[repo] = consumed.get(repo, 0) + consumption.amount
        repos = tuple(
            RepoBalance(
                repo=repo,
                visibility=self._repo_visibility[repo],
                allocated=allocated[repo],
                consumed=consumed.get(repo, 0),
            )
            for repo in sorted(allocated)
        )
        return LedgerSnapshot(
            period=period,
            minted=self.minted_through(period),
            allocated=sum(allocated.values()),
            consumed=sum(consumed.values()),
            repos=repos,
        )

    def _add_mint(
        self,
        entry_id: str,
        kind: str,
        amount: int,
        start_period: int,
        interval: int,
        occurrences: int,
    ) -> Mint:
        entry_id = self._new_id(entry_id)
        amount = _require_int(amount, "amount", 1)
        start_period = self._next_period(start_period)
        mint = Mint(entry_id, kind, amount, start_period, interval, occurrences)
        self._mints[entry_id] = mint
        self._last_period = start_period
        return mint

    def _new_id(self, entry_id: object) -> str:
        entry_id = _require_id(entry_id, "entry_id")
        if (
            entry_id in self._mints
            or entry_id in self._allocations
            or entry_id in self._consumptions
        ):
            raise LedgerError(f"duplicate entry_id {entry_id!r}")
        return entry_id

    def _next_period(self, period: object) -> int:
        period = _require_int(period, "period", 0)
        if period < self._last_period:
            raise LedgerError(
                f"period {period} is earlier than the last recorded period "
                f"{self._last_period}"
            )
        return period


def render_snapshot(snapshot: LedgerSnapshot) -> str:
    """Render a snapshot as plain text suitable for a Graded delivery note."""
    lines = [
        f"Subnet Gamma credit ledger as of period {snapshot.period}",
        f"Minted: {snapshot.minted}",
        f"Allocated: {snapshot.allocated}",
        f"Consumed (settled): {snapshot.consumed}",
        f"Unallocated: {snapshot.unallocated}",
        f"Outstanding: {snapshot.outstanding}",
    ]
    if snapshot.repos:
        lines.append("")
        lines.extend(
            f"- {balance.repo} ({balance.visibility}): allocated "
            f"{balance.allocated}, consumed {balance.consumed}, "
            f"remaining {balance.remaining}"
            for balance in snapshot.repos
        )
    lines.extend(["", f"-- {SIGN_OFF}"])
    return "\n".join(lines) + "\n"
