"""Repository offload readiness digest.

Ranks bounded module candidates for offloading and formats a short summary
signed "The Ormas team".  A candidate is a :class:`ModuleCandidate` (or a
mapping with the same keys): ``module`` path, ``repo_kind`` (``public repo`` or
``private repo``), ``readiness`` (0-100), ``lines`` of code and optional
``has_tests``.  Only modules whose size is within ``max_lines`` are eligible
("bounded"); the best ``top_n`` are listed, ordered by readiness, then smaller
size, then tested modules, then name.  Output is deterministic; standard
library only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_LINES",
    "DEFAULT_TOP_N",
    "REPO_KINDS",
    "SIGNATURE",
    "ModuleCandidate",
    "build_digest",
    "format_digest",
    "render_digest",
    "tier_for",
]

SIGNATURE = "The Ormas team"
REPO_KINDS = ("public repo", "private repo")
DEFAULT_TOP_N = 5
DEFAULT_MAX_LINES = 400
_TIERS = ((80, "Graded A"), (60, "Graded B"), (0, "Graded C"))


def tier_for(readiness: int) -> str:
    """Return the Graded tier label for a readiness score."""
    for floor, label in _TIERS:
        if readiness >= floor:
            return label
    return _TIERS[-1][1]


def _clean(text: str) -> str:
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


@dataclass(frozen=True)
class ModuleCandidate:
    module: str
    repo_kind: str
    readiness: int
    lines: int
    has_tests: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.module, str) or not _clean(self.module):
            raise ValueError("module must be a non-empty string")
        kind = self.repo_kind.strip().lower() if isinstance(self.repo_kind, str) else None
        if kind not in REPO_KINDS:
            raise ValueError(f"repo_kind must be one of {', '.join(REPO_KINDS)}")
        for field in ("readiness", "lines"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an integer")
        if not 0 <= self.readiness <= 100:
            raise ValueError("readiness must be between 0 and 100")
        if self.lines < 1:
            raise ValueError("lines must be positive")
        object.__setattr__(self, "module", _clean(self.module))
        object.__setattr__(self, "repo_kind", kind)
        object.__setattr__(self, "has_tests", bool(self.has_tests))

    @property
    def tier(self) -> str:
        return tier_for(self.readiness)


def _coerce(item: Any) -> ModuleCandidate:
    if isinstance(item, ModuleCandidate):
        return item
    if isinstance(item, Mapping):
        try:
            return ModuleCandidate(
                module=item["module"],
                repo_kind=item["repo_kind"],
                readiness=item["readiness"],
                lines=item["lines"],
                has_tests=item.get("has_tests", False),
            )
        except KeyError as exc:
            raise ValueError(f"candidate missing key: {exc.args[0]}") from None
    raise TypeError("candidates must be ModuleCandidate or mapping items")


def build_digest(
    candidates: Iterable[Any],
    top_n: int = DEFAULT_TOP_N,
    max_lines: int = DEFAULT_MAX_LINES,
) -> dict[str, Any]:
    """Rank eligible candidates and return a summary mapping."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1:
        raise ValueError("max_lines must be a positive integer")
    items = [_coerce(c) for c in candidates]
    eligible = [c for c in items if c.lines <= max_lines]
    eligible.sort(key=lambda c: (-c.readiness, c.lines, not c.has_tests, c.module, c.repo_kind))
    return {
        "total": len(items),
        "eligible": len(eligible),
        "excluded": len(items) - len(eligible),
        "max_lines": max_lines,
        "top": eligible[:top_n],
    }


def format_digest(digest: Mapping[str, Any]) -> str:
    """Format a digest produced by :func:`build_digest`."""
    out = [
        "Repo offload readiness digest",
        f"Candidates: {digest['total']} total, {digest['eligible']} within "
        f"{digest['max_lines']} lines, {digest['excluded']} too large",
    ]
    top = digest["top"]
    if not top:
        out.append("No bounded module candidates.")
    else:
        out.append("Top candidates:")
        for rank, c in enumerate(top, 1):
            tests = "tests" if c.has_tests else "no tests"
            out.append(
                f"{rank}. {c.module} [{c.repo_kind}] {c.tier} "
                f"score {c.readiness}, {c.lines} lines, {tests}"
            )
    out += ["", f"Signed, {SIGNATURE}"]
    return "\n".join(out) + "\n"


def render_digest(
    candidates: Iterable[Any],
    top_n: int = DEFAULT_TOP_N,
    max_lines: int = DEFAULT_MAX_LINES,
) -> str:
    """Build and format the digest in one call."""
    return format_digest(build_digest(candidates, top_n, max_lines))
