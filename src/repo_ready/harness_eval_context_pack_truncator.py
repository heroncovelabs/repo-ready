"""Deterministic packing of prioritized repository snippets into a budget.

An evaluation harness often has to show a reviewer, or a Graded check, the most
relevant parts of a public repo or private repo while staying within a strict
size budget.  :func:`pack_context` takes :class:`Snippet` values, orders them
by descending ``priority`` (ties broken by ``path``) and appends each rendered
block while it fits.  The budget is measured either in UTF-8 ``"bytes"`` or in
``"chars"`` (code points) and is never exceeded.

Each block is a header line ``### <path>`` followed by the snippet text;
blocks are joined by a blank line.  When a block does not fit and
``allow_partial`` is true, the snippet is cut to the remaining space (never
splitting a multi-byte character) and :data:`TRUNCATION_MARKER` is appended;
packing stops after that, since the budget is then exhausted.  A snippet that
cannot be packed at all is dropped and lower-priority ones may still fit.

The result depends only on the set of snippets and the options, never on
input order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

UNITS = ("bytes", "chars")
TRUNCATION_MARKER = "\n[truncated]"
BLOCK_SEPARATOR = "\n\n"


class ContextPackError(ValueError):
    """Raised for malformed snippets or packing options."""


@dataclass(frozen=True)
class Snippet:
    """A piece of repository text to pack; higher ``priority`` packs first."""

    path: str
    text: str
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ContextPackError("snippet path must be a non-empty string")
        if "\n" in self.path or "\r" in self.path:
            raise ContextPackError(f"snippet path must be a single line: {self.path!r}")
        if not isinstance(self.text, str):
            raise ContextPackError(
                f"snippet {self.path!r}: text must be a string,"
                f" got {type(self.text).__name__}"
            )
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ContextPackError(
                f"snippet {self.path!r}: priority must be an integer,"
                f" got {type(self.priority).__name__}"
            )


@dataclass(frozen=True)
class PackedEntry:
    """A snippet placed in the pack; ``size`` is its block cost in the unit."""

    path: str
    priority: int
    size: int
    truncated: bool


@dataclass(frozen=True)
class PackResult:
    """The packed text plus an account of what was kept and dropped."""

    text: str
    unit: str
    budget: int
    used: int
    included: tuple[PackedEntry, ...]
    dropped: tuple[str, ...]

    @property
    def truncated(self) -> bool:
        """Whether any included snippet was cut short."""
        return any(entry.truncated for entry in self.included)


def measure(text: str, unit: str) -> int:
    """Return the size of ``text`` in ``unit`` (``"bytes"`` or ``"chars"``)."""
    _check_unit(unit)
    if unit == "bytes":
        return len(text.encode("utf-8"))
    return len(text)


def truncate_to(text: str, limit: int, unit: str) -> str:
    """Return the longest prefix of ``text`` whose size is at most ``limit``.

    In ``"bytes"`` mode a multi-byte character is never split.  Raises
    :class:`ContextPackError` for a negative or non-integer ``limit``.
    """
    _check_unit(unit)
    _check_budget(limit, "limit")
    if unit == "chars":
        return text[:limit]
    return text.encode("utf-8")[:limit].decode("utf-8", errors="ignore")


def render_block(path: str, text: str) -> str:
    """Return the block for one snippet: a ``### path`` header and its text."""
    return f"### {path}\n{text}"


def order_snippets(snippets: Iterable[Snippet]) -> tuple[Snippet, ...]:
    """Validate ``snippets`` and return them in packing order.

    Raises :class:`ContextPackError` for non-:class:`Snippet` items or
    duplicate paths.
    """
    by_path: dict[str, Snippet] = {}
    for snippet in snippets:
        if not isinstance(snippet, Snippet):
            raise ContextPackError(f"expected Snippet, got {type(snippet).__name__}")
        if snippet.path in by_path:
            raise ContextPackError(f"duplicate snippet path: {snippet.path!r}")
        by_path[snippet.path] = snippet
    return tuple(sorted(by_path.values(), key=lambda s: (-s.priority, s.path)))


def pack_context(
    snippets: Iterable[Snippet],
    budget: int,
    *,
    unit: str = "bytes",
    allow_partial: bool = True,
) -> PackResult:
    """Pack ``snippets`` into at most ``budget`` units, highest priority first.

    Raises :class:`ContextPackError` for an unknown ``unit``, a negative or
    non-integer ``budget``, or invalid snippets.
    """
    _check_unit(unit)
    _check_budget(budget, "budget")
    if not isinstance(allow_partial, bool):
        raise ContextPackError("allow_partial must be a boolean")

    parts: list[str] = []
    included: list[PackedEntry] = []
    dropped: list[str] = []
    used = 0
    exhausted = False
    for snippet in order_snippets(snippets):
        if exhausted:
            dropped.append(snippet.path)
            continue
        separator = BLOCK_SEPARATOR if parts else ""
        block = separator + render_block(snippet.path, snippet.text)
        cost = measure(block, unit)
        remaining = budget - used
        if cost <= remaining:
            parts.append(block)
            included.append(PackedEntry(snippet.path, snippet.priority, cost, False))
            used += cost
            continue
        if allow_partial:
            frame = separator + render_block(snippet.path, "") + TRUNCATION_MARKER
            room = remaining - measure(frame, unit)
            kept = truncate_to(snippet.text, room, unit) if room > 0 else ""
            if kept:
                block = separator + render_block(snippet.path, kept) + TRUNCATION_MARKER
                cost = measure(block, unit)
                parts.append(block)
                included.append(PackedEntry(snippet.path, snippet.priority, cost, True))
                used += cost
                exhausted = True
                continue
        dropped.append(snippet.path)
    return PackResult(
        text="".join(parts),
        unit=unit,
        budget=budget,
        used=used,
        included=tuple(included),
        dropped=tuple(dropped),
    )


def _check_unit(unit: str) -> None:
    if unit not in UNITS:
        raise ContextPackError(f"unit must be one of {UNITS}, got {unit!r}")


def _check_budget(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContextPackError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ContextPackError(f"{name} must be non-negative, got {value}")
