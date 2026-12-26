"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl` record.  Directive names are matched case-insensitively.
Delta-seconds values (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be plain ASCII digits; negative, fractional, signed or otherwise
non-integer values are treated as absent instead of raising.  Repeated
delta-seconds directives with conflicting values are also treated as absent.

``decide_action`` maps a response's directives, its current age and the
cache type (shared or private) to one of four deterministic actions:

* ``bypass`` - the response must not be stored or reused.
* ``store_fresh`` - the stored response is fresh and may be served.
* ``serve_stale`` - the response is stale but within its
  ``stale-while-revalidate`` window.
* ``revalidate`` - the response must be revalidated with the origin first.

Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "current_age",
    "decide_action",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
]

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_SECONDS = re.compile(r"[0-9]+")
_TOKEN_SPLIT = re.compile(r'(?:"[^"]*"|[^,"])+')
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.  Absent directives are ``None``/``False``."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False


def _parse_delta(value: Optional[str]) -> Optional[int]:
    """Return ``value`` as a non-negative integer, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip().strip('"').strip()
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return int(value)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value (request or response).

    ``None``, empty or non-string input yields an empty :class:`CacheControl`.
    """
    if not isinstance(header, str) or not header.strip():
        return CacheControl()

    seen: dict[str, list[Optional[str]]] = {}
    flags = set()
    for raw in _TOKEN_SPLIT.findall(header):
        item = raw.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _DELTA_DIRECTIVES:
            seen.setdefault(name, []).append(value if sep else None)
        else:
            flags.add(name)

    def delta(name: str) -> Optional[int]:
        values = seen.get(name)
        if not values:
            return None
        parsed = {_parse_delta(v) for v in values}
        if len(parsed) != 1 or None in parsed:
            return None
        return parsed.pop()

    return CacheControl(
        max_age=delta("max-age"),
        s_maxage=delta("s-maxage"),
        stale_while_revalidate=delta("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
    )


def parse_age_header(value: Optional[str]) -> Optional[int]:
    """Parse an ``Age`` header value; malformed or negative values give ``None``."""
    return _parse_delta(value)


def freshness_lifetime(cc: CacheControl, shared: bool) -> int:
    """Return the freshness lifetime in seconds.

    A shared cache uses ``s-maxage`` when present, otherwise ``max-age``.
    A private cache ignores ``s-maxage``.  Without either, the lifetime is 0.
    """
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    age_header: Optional[str] = None,
    date_epoch: Optional[int] = None,
    now_epoch: Optional[int] = None,
) -> int:
    """Return the current age in seconds, never negative.

    The apparent age is ``now - Date`` when both timestamps are known.  The
    ``Age`` header is used when it is a valid integer and is larger.  A
    malformed ``Age`` header is ignored.
    """
    apparent = 0
    if date_epoch is not None and now_epoch is not None:
        apparent = max(0, now_epoch - date_epoch)
    header_age = parse_age_header(age_header) or 0
    return max(apparent, header_age)


def decide_action(
    response: CacheControl,
    age: int,
    shared: bool,
    request: Optional[CacheControl] = None,
) -> str:
    """Return the cache action for a stored response.

    Precedence: ``no-store`` (request or response) forces ``bypass``, even
    over ``no-cache``.  A ``private`` response is bypassed by a shared cache.
    ``no-cache`` forces ``revalidate``.  Otherwise the age is compared with
    the freshness lifetime; a request ``max-age`` caps the acceptable age.
    A stale response within ``stale-while-revalidate`` is ``serve_stale``.
    """
    request = request or CacheControl()
    if response.no_store or request.no_store:
        return ACTION_BYPASS
    if shared and response.private:
        return ACTION_BYPASS
    if response.no_cache or request.no_cache:
        return ACTION_REVALIDATE

    age = max(0, int(age))
    lifetime = freshness_lifetime(response, shared)
    if request.max_age is not None and age > request.max_age:
        return ACTION_REVALIDATE
    if age < lifetime:
        return ACTION_STORE_FRESH

    swr = response.stale_while_revalidate or 0
    if age - lifetime < swr:
        return ACTION_SERVE_STALE
    return ACTION_REVALIDATE
