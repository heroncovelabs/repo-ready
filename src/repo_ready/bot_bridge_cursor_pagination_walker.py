"""Walk cursor-paginated Bot Bridge listings with safety bounds.

``walk_pages`` repeatedly calls a caller-supplied ``fetch_page(cursor)``
function and aggregates the items. Each page is a mapping with an ``items``
list and an optional ``next_cursor``. The walk stops when there is no next
cursor, when a cursor repeats (cycle detected), or when ``max_pages`` pages
have been fetched. It works the same for public repo and private repo
listings. Only the standard library is used and no network access happens
here: the caller owns the fetching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

__all__ = [
    "DEFAULT_MAX_PAGES",
    "STOP_COMPLETE",
    "STOP_CYCLE",
    "STOP_MAX_PAGES",
    "PaginationError",
    "WalkResult",
    "walk_pages",
]

DEFAULT_MAX_PAGES = 100
STOP_COMPLETE = "complete"
STOP_CYCLE = "cycle"
STOP_MAX_PAGES = "max_pages"


class PaginationError(ValueError):
    """Raised for invalid arguments or malformed pages."""


@dataclass
class WalkResult:
    items: List[Any] = field(default_factory=list)
    pages: int = 0
    cursors: List[Optional[str]] = field(default_factory=list)
    stop_reason: str = STOP_COMPLETE
    next_cursor: Optional[str] = None

    @property
    def complete(self) -> bool:
        return self.stop_reason == STOP_COMPLETE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "items": list(self.items),
            "pages": self.pages,
            "cursors": list(self.cursors),
            "stop_reason": self.stop_reason,
            "next_cursor": self.next_cursor,
            "complete": self.complete,
        }


def walk_pages(
    fetch_page: Callable[[Optional[str]], Dict[str, Any]],
    *,
    start_cursor: Optional[str] = None,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> WalkResult:
    """Aggregate all pages, stopping on completion, a cycle, or ``max_pages``.

    On a cycle or page limit, ``next_cursor`` holds the cursor not fetched.
    """
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
        raise PaginationError("max_pages must be an integer >= 1")
    if not callable(fetch_page):
        raise PaginationError("fetch_page must be callable")

    result = WalkResult()
    seen = set()
    cursor = start_cursor
    while True:
        if result.pages >= max_pages:
            result.stop_reason = STOP_MAX_PAGES
            result.next_cursor = cursor
            return result
        if cursor is not None:
            if cursor in seen:
                result.stop_reason = STOP_CYCLE
                result.next_cursor = cursor
                return result
            seen.add(cursor)
        page = fetch_page(cursor)
        if not isinstance(page, dict):
            raise PaginationError("page must be a mapping")
        items = page.get("items", [])
        if not isinstance(items, (list, tuple)):
            raise PaginationError("page items must be a list")
        nxt = page.get("next_cursor")
        if nxt == "":
            nxt = None
        if nxt is not None and not isinstance(nxt, str):
            raise PaginationError("next_cursor must be a string or None")
        result.items.extend(items)
        result.pages += 1
        result.cursors.append(cursor)
        if nxt is None:
            result.stop_reason = STOP_COMPLETE
            result.next_cursor = None
            return result
        cursor = nxt
