"""Remove redundant overlapping line ranges from multi-file code excerpts.

When context for a Graded review is assembled from a public repo or a private
repo, several collectors often request overlapping slices of the same file
(``a.py:10-30`` and ``a.py:25-40``).  Emitting both would repeat lines 25-30.
:func:`dedupe_ranges` collapses such requests into the minimal set of
disjoint ranges per file, and :func:`render_excerpts` turns the result into a
single text block with one header per range.

Ranges are 1-based and inclusive.  Paths are normalized to relative POSIX
form so ``./src/a.py`` and ``src\\a.py`` refer to the same file.  Output is
always sorted by path, then by start line, independent of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath


class ExcerptRangeError(ValueError):
    """Raised for malformed ranges, paths, or missing source text."""


def normalize_path(path: str) -> str:
    """Return ``path`` as a relative POSIX path, rejecting unsafe values."""
    if not isinstance(path, str) or not path.strip():
        raise ExcerptRangeError("path must be a non-empty string")
    text = path.strip().replace("\\", "/")
    pure = PurePosixPath(text)
    if pure.is_absolute() or (len(text) > 1 and text[1] == ":"):
        raise ExcerptRangeError(f"path must be relative: {path!r}")
    if ".." in pure.parts:
        raise ExcerptRangeError(f"path must not contain '..': {path!r}")
    normalized = str(pure)
    if normalized == ".":
        raise ExcerptRangeError(f"path must name a file: {path!r}")
    return normalized


def _check_line(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExcerptRangeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ExcerptRangeError(f"{name} must be >= 1, got {value}")
    return value


@dataclass(frozen=True, order=True)
class ExcerptRange:
    """An inclusive, 1-based line range within one file."""

    path: str
    start: int
    end: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", normalize_path(self.path))
        start = _check_line("start", self.start)
        end = _check_line("end", self.end)
        if end < start:
            raise ExcerptRangeError(
                f"{self.path}: end ({end}) must be >= start ({start})"
            )

    @property
    def line_count(self) -> int:
        return self.end - self.start + 1

    def label(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"


@dataclass(frozen=True)
class DedupeResult:
    """Disjoint ranges plus how many requested lines were redundant."""

    ranges: tuple[ExcerptRange, ...]
    requested_lines: int
    kept_lines: int

    @property
    def redundant_lines(self) -> int:
        return self.requested_lines - self.kept_lines


def dedupe_ranges(
    ranges: Iterable[ExcerptRange], *, merge_adjacent: bool = True
) -> DedupeResult:
    """Merge overlapping ranges per file into a sorted, disjoint tuple.

    With ``merge_adjacent`` (the default), touching ranges such as ``1-5`` and
    ``6-9`` are also joined into ``1-9`` so the rendered excerpt has fewer
    headers; set it to ``False`` to merge only ranges that share a line.
    """
    if isinstance(ranges, (str, bytes)):
        raise ExcerptRangeError("ranges must be an iterable of ExcerptRange")
    try:
        items = list(ranges)
    except TypeError:
        raise ExcerptRangeError("ranges must be an iterable of ExcerptRange") from None
    for item in items:
        if not isinstance(item, ExcerptRange):
            raise ExcerptRangeError(
                f"expected ExcerptRange, got {type(item).__name__}"
            )

    gap = 1 if merge_adjacent else 0
    merged: list[ExcerptRange] = []
    for item in sorted(items):
        last = merged[-1] if merged else None
        if last is not None and last.path == item.path and item.start <= last.end + gap:
            if item.end > last.end:
                merged[-1] = ExcerptRange(last.path, last.start, item.end)
        else:
            merged.append(item)

    return DedupeResult(
        ranges=tuple(merged),
        requested_lines=sum(item.line_count for item in items),
        kept_lines=sum(item.line_count for item in merged),
    )


def render_excerpts(
    ranges: Iterable[ExcerptRange],
    sources: Mapping[str, str],
    *,
    merge_adjacent: bool = True,
) -> str:
    """Render deduplicated excerpts from ``sources`` (path -> file text).

    Each range is preceded by a ``# path:start-end`` header and ranges are
    separated by a blank line.  Raises :class:`ExcerptRangeError` when a file
    is missing from ``sources`` or a range runs past the end of its file.
    """
    if not isinstance(sources, Mapping):
        raise ExcerptRangeError("sources must be a mapping of path to text")
    texts: dict[str, str] = {}
    for path, text in sources.items():
        if not isinstance(text, str):
            raise ExcerptRangeError(f"source text for {path!r} must be a string")
        texts[normalize_path(path)] = text

    blocks: list[str] = []
    for item in dedupe_ranges(ranges, merge_adjacent=merge_adjacent).ranges:
        if item.path not in texts:
            raise ExcerptRangeError(f"no source text for {item.path!r}")
        lines = texts[item.path].splitlines()
        if item.end > len(lines):
            raise ExcerptRangeError(
                f"{item.label()} exceeds file length ({len(lines)} lines)"
            )
        body = "\n".join(lines[item.start - 1 : item.end])
        blocks.append(f"# {item.label()}\n{body}")
    return "\n\n".join(blocks)
