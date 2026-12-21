"""Attribute settled swarm wave costs by milestone, subsystem and task tier.

A :class:`WaveCostReceipt` records what one swarm task cost once its wave
settled: the ``milestone`` it served, the ``wave`` it ran in, its
``task_tier`` (for example ``"Graded"``), whether it ran against a
``"public repo"`` or a ``"private repo"``, the repository-relative
``touched_paths`` it edited and the ``settled_cost``.  Only receipts whose
``status`` is ``"settled"`` are attributed; pending and voided receipts are
counted but never contribute cost.

:func:`attribute_wave_costs` returns a :class:`CostAttribution` with totals per
milestone, per subsystem directory, per task tier and per repo visibility.
A receipt's subsystem directories are the leading ``depth`` directory parts of
its touched paths (``"."`` for files at the repository root).  When a receipt
touches several subsystems its cost is split evenly in whole cents; leftover
cents go to the subsystems in sorted order, so every breakdown sums exactly to
the settled total.

All money is :class:`decimal.Decimal` in whole cents; floats are rejected.
Breakdowns are sorted by key and independent of receipt order.  Only the
Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import PurePosixPath

__all__ = [
    "RECEIPT_STATUSES",
    "REPO_VISIBILITIES",
    "CostAttribution",
    "CostAttributionError",
    "WaveCostReceipt",
    "attribute_wave_costs",
    "render_attribution_markdown",
    "subsystem_directory",
]

RECEIPT_STATUSES = ("settled", "pending", "voided")
REPO_VISIBILITIES = ("public repo", "private repo")
ROOT_SUBSYSTEM = "."
SIGNATURE = "The Ormas team"

_CENTS = Decimal("0.01")


class CostAttributionError(ValueError):
    """Raised for malformed receipts or attribution options."""


def _label(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CostAttributionError(f"{name} must be a non-empty string")
    return value.strip()


def _cost(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise CostAttributionError(
            f"settled_cost must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise CostAttributionError(f"settled_cost is not a valid decimal: {value!r}") from None
    if not amount.is_finite():
        raise CostAttributionError("settled_cost must be finite")
    if amount < 0:
        raise CostAttributionError("settled_cost must not be negative")
    if amount != amount.quantize(_CENTS):
        raise CostAttributionError("settled_cost must be in whole cents")
    return amount.quantize(_CENTS)


def _normalize_path(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CostAttributionError("touched paths must be non-empty strings")
    text = value.strip().replace("\\", "/")
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts:
        raise CostAttributionError(f"touched path must be repository-relative: {value!r}")
    if not path.parts or path.parts == (".",):
        raise CostAttributionError(f"touched path must name a file: {value!r}")
    return path.as_posix()


def _check_depth(depth: object) -> int:
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise CostAttributionError("depth must be a positive integer")
    return depth


def subsystem_directory(path: str, depth: int = 2) -> str:
    """Return the leading ``depth`` directory parts of a repository path.

    Files at the repository root map to ``"."``.
    """
    depth = _check_depth(depth)
    directories = PurePosixPath(_normalize_path(path)).parent.parts[:depth]
    return "/".join(directories) if directories else ROOT_SUBSYSTEM


@dataclass(frozen=True)
class WaveCostReceipt:
    """The cost of one swarm task in one wave.

    Labels are stripped, ``touched_paths`` are normalized to a sorted,
    de-duplicated tuple of POSIX paths and ``settled_cost`` to a ``Decimal``
    in whole cents.  Invalid values raise :class:`CostAttributionError`.
    """

    receipt_id: str
    milestone: str
    wave: int
    task_tier: str
    touched_paths: tuple[str, ...]
    settled_cost: Decimal
    repo_visibility: str = "public repo"
    status: str = "settled"

    def __post_init__(self) -> None:
        for name in ("receipt_id", "milestone", "task_tier"):
            object.__setattr__(self, name, _label(name, getattr(self, name)))
        if isinstance(self.wave, bool) or not isinstance(self.wave, int) or self.wave < 0:
            raise CostAttributionError(
                f"receipt {self.receipt_id!r}: wave must be a non-negative integer"
            )
        if self.repo_visibility not in REPO_VISIBILITIES:
            raise CostAttributionError(
                f"receipt {self.receipt_id!r}: repo_visibility must be one of "
                f"{', '.join(REPO_VISIBILITIES)}"
            )
        if self.status not in RECEIPT_STATUSES:
            raise CostAttributionError(
                f"receipt {self.receipt_id!r}: status must be one of "
                f"{', '.join(RECEIPT_STATUSES)}"
            )
        if isinstance(self.touched_paths, str) or not isinstance(
            self.touched_paths, Iterable
        ):
            raise CostAttributionError(
                f"receipt {self.receipt_id!r}: touched_paths must be a sequence of paths"
            )
        paths = tuple(sorted({_normalize_path(path) for path in self.touched_paths}))
        if not paths:
            raise CostAttributionError(
                f"receipt {self.receipt_id!r}: touched_paths must not be empty"
            )
        object.__setattr__(self, "touched_paths", paths)
        object.__setattr__(self, "settled_cost", _cost(self.settled_cost))

    @property
    def is_settled(self) -> bool:
        """True when the receipt's wave has settled."""
        return self.status == "settled"


@dataclass(frozen=True)
class CostAttribution:
    """Settled cost totals, each breakdown sorted by key."""

    total: Decimal
    settled_receipts: int
    excluded_receipts: int
    by_milestone: tuple[tuple[str, Decimal], ...]
    by_subsystem: tuple[tuple[str, Decimal], ...]
    by_task_tier: tuple[tuple[str, Decimal], ...]
    by_repo_visibility: tuple[tuple[str, Decimal], ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping with amounts as strings."""

        def section(rows: tuple[tuple[str, Decimal], ...]) -> dict[str, str]:
            return {key: str(amount) for key, amount in rows}

        return {
            "total": str(self.total),
            "settled_receipts": self.settled_receipts,
            "excluded_receipts": self.excluded_receipts,
            "by_milestone": section(self.by_milestone),
            "by_subsystem": section(self.by_subsystem),
            "by_task_tier": section(self.by_task_tier),
            "by_repo_visibility": section(self.by_repo_visibility),
        }


def _split_cents(amount: Decimal, keys: tuple[str, ...]) -> dict[str, Decimal]:
    cents = int(amount / _CENTS)
    share, leftover = divmod(cents, len(keys))
    return {
        key: Decimal(share + (1 if index < leftover else 0)) * _CENTS
        for index, key in enumerate(keys)
    }


def _add(totals: dict[str, Decimal], key: str, amount: Decimal) -> None:
    totals[key] = totals.get(key, Decimal("0.00")) + amount


def _sorted_rows(totals: Mapping[str, Decimal]) -> tuple[tuple[str, Decimal], ...]:
    return tuple(sorted(totals.items()))


def attribute_wave_costs(
    receipts: Iterable[WaveCostReceipt], *, depth: int = 2
) -> CostAttribution:
    """Attribute the cost of settled receipts by milestone, subsystem and tier.

    ``depth`` is the number of leading directory parts that name a subsystem.
    Raises :class:`CostAttributionError` for non-receipt items or duplicate
    receipt ids.
    """
    depth = _check_depth(depth)
    seen: set[str] = set()
    settled: list[WaveCostReceipt] = []
    excluded = 0
    for receipt in receipts:
        if not isinstance(receipt, WaveCostReceipt):
            raise CostAttributionError(
                f"expected WaveCostReceipt, got {type(receipt).__name__}"
            )
        if receipt.receipt_id in seen:
            raise CostAttributionError(f"duplicate receipt_id {receipt.receipt_id!r}")
        seen.add(receipt.receipt_id)
        if receipt.is_settled:
            settled.append(receipt)
        else:
            excluded += 1

    total = Decimal("0.00")
    by_milestone: dict[str, Decimal] = {}
    by_subsystem: dict[str, Decimal] = {}
    by_task_tier: dict[str, Decimal] = {}
    by_repo_visibility: dict[str, Decimal] = {}
    for receipt in sorted(settled, key=lambda item: item.receipt_id):
        cost = receipt.settled_cost
        total += cost
        _add(by_milestone, receipt.milestone, cost)
        _add(by_task_tier, receipt.task_tier, cost)
        _add(by_repo_visibility, receipt.repo_visibility, cost)
        subsystems = tuple(
            sorted({subsystem_directory(path, depth) for path in receipt.touched_paths})
        )
        for subsystem, share in _split_cents(cost, subsystems).items():
            _add(by_subsystem, subsystem, share)

    return CostAttribution(
        total=total,
        settled_receipts=len(settled),
        excluded_receipts=excluded,
        by_milestone=_sorted_rows(by_milestone),
        by_subsystem=_sorted_rows(by_subsystem),
        by_task_tier=_sorted_rows(by_task_tier),
        by_repo_visibility=_sorted_rows(by_repo_visibility),
    )


def render_attribution_markdown(attribution: CostAttribution) -> str:
    """Render the attribution as a Markdown report signed by the Ormas team."""
    lines = [
        "# Settled wave cost attribution",
        "",
        f"- Total settled cost: {attribution.total}",
        f"- Settled receipts: {attribution.settled_receipts}",
        f"- Excluded receipts (pending or voided): {attribution.excluded_receipts}",
    ]
    sections = (
        ("Milestone", attribution.by_milestone),
        ("Subsystem directory", attribution.by_subsystem),
        ("Task tier", attribution.by_task_tier),
        ("Repo visibility", attribution.by_repo_visibility),
    )
    for title, rows in sections:
        lines.extend(["", f"## By {title.lower()}", "", f"| {title} | Cost |", "| --- | ---: |"])
        if rows:
            lines.extend(f"| `{key}` | {amount} |" for key, amount in rows)
        else:
            lines.append("| _none_ | 0.00 |")
    lines.extend(["", f"— {SIGNATURE}", ""])
    return "\n".join(lines)
