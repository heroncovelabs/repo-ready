"""Expand safe, non-recursive brace patterns into ordered string lists.

Pure standard library.  :func:`expand_braces` supports comma lists
(``{a,b,c}``) and integer ranges (``{1..5}``, ``{5..1}``, ``{01..10}``).
Several groups in one pattern expand as a cartesian product, leftmost group
varying slowest.  Nesting is rejected, as are unbalanced braces and
expansions larger than ``max_results``.
"""

from __future__ import annotations

DEFAULT_MAX_RESULTS = 1000


class BraceExpansionError(ValueError):
    """Raised for an invalid pattern or an expansion over the limit."""


def _is_int(s: str) -> bool:
    digits = s[1:] if s[:1] == "-" else s
    return digits.isascii() and digits.isdigit()


def _range_bounds(body: str) -> tuple[str, str] | None:
    parts = body.split("..")
    if len(parts) != 2 or not (_is_int(parts[0]) and _is_int(parts[1])):
        return None
    return parts[0], parts[1]


def _range_size(body: str) -> int | None:
    bounds = _range_bounds(body)
    if bounds is None:
        return None
    return abs(int(bounds[1]) - int(bounds[0])) + 1


def _parse_range(body: str) -> list[str] | None:
    bounds = _range_bounds(body)
    if bounds is None:
        return None
    lo_s, hi_s = bounds
    lo, hi = int(lo_s), int(hi_s)
    pad = 0
    for s in bounds:
        digits = s.lstrip("-")
        if len(digits) > 1 and digits[0] == "0":
            pad = max(pad, len(s))
    step = 1 if hi >= lo else -1
    return [str(v).zfill(pad) if pad else str(v) for v in range(lo, hi + step, step)]


def _split_list(body: str) -> list[str]:
    options: list[str] = []
    cur: list[str] = []
    k = 0
    while k < len(body):
        c = body[k]
        if c == "\\" and k + 1 < len(body):
            cur.append(body[k + 1])
            k += 2
        elif c == ",":
            options.append("".join(cur))
            cur = []
            k += 1
        else:
            cur.append(c)
            k += 1
    options.append("".join(cur))
    return options


def _group_end(pattern: str, start: int) -> int:
    """Return the index of the ``}`` closing the group opened at ``start``."""
    j = start + 1
    n = len(pattern)
    while j < n and pattern[j] != "}":
        if pattern[j] == "{":
            raise BraceExpansionError(f"nested '{{' at index {j}")
        if pattern[j] == "\\":
            j += 1
        j += 1
    if j >= n:
        raise BraceExpansionError(f"unbalanced '{{' at index {start}")
    return j


def _split(pattern: str, max_results: int | None = None) -> list[str | list[str]]:
    """Split into literal strings and option lists.

    When ``max_results`` is given, a range larger than it is rejected before
    it is materialised.
    """
    segments: list[str | list[str]] = []
    literal: list[str] = []
    i, n = 0, len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\" and i + 1 < n:
            literal.append(pattern[i + 1])
            i += 2
        elif ch == "}":
            raise BraceExpansionError(f"unbalanced '}}' at index {i}")
        elif ch == "{":
            j = _group_end(pattern, i)
            body = pattern[i + 1 : j]
            options: list[str] | None
            if "," in body:
                options = _split_list(body)
            else:
                size = _range_size(body)
                if size is not None and max_results is not None and size > max_results:
                    raise BraceExpansionError(
                        f"expansion exceeds max_results={max_results}"
                    )
                options = _parse_range(body)
            if options is None:
                literal.append(pattern[i : j + 1])
            else:
                if literal:
                    segments.append("".join(literal))
                    literal = []
                segments.append(options)
            i = j + 1
        else:
            literal.append(ch)
            i += 1
    if literal:
        segments.append("".join(literal))
    return segments


def count_expansions(pattern: str) -> int:
    """Return how many strings ``pattern`` expands to (ignoring any limit)."""
    if not isinstance(pattern, str):
        raise TypeError("pattern must be a str")
    total = 1
    for seg in _split(pattern):
        if isinstance(seg, list):
            total *= len(seg)
    return total


def expand_braces(pattern: str, max_results: int = DEFAULT_MAX_RESULTS) -> list[str]:
    """Expand ``pattern`` into a deterministic ordered list of strings.

    Raises :class:`TypeError` for a non-string pattern or non-int limit,
    :class:`ValueError` for ``max_results < 1`` and
    :class:`BraceExpansionError` for unbalanced or nested braces, or when the
    expansion would exceed ``max_results``.
    """
    if not isinstance(pattern, str):
        raise TypeError("pattern must be a str")
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise TypeError("max_results must be an int")
    if max_results < 1:
        raise ValueError("max_results must be >= 1")
    segments = _split(pattern, max_results)
    total = 1
    for seg in segments:
        if isinstance(seg, list):
            total *= len(seg)
            if total > max_results:
                raise BraceExpansionError(
                    f"expansion exceeds max_results={max_results}"
                )
    results = [""]
    for seg in segments:
        if isinstance(seg, str):
            results = [r + seg for r in results]
        else:
            results = [r + o for r in results for o in seg]
    return results
