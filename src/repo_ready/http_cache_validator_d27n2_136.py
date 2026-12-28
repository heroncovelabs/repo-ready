"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value.  Directive names are matched
case-insensitively.  Delta-seconds values (``max-age``, ``s-maxage``,
``stale-while-revalidate``, ``max-stale``, ``min-fresh``) must be plain
non-negative integers; anything else (negative, non-integer, empty, repeated
with conflicting values) is ignored and recorded as ``None`` rather than
raised, so malformed headers never crash the cache.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1
and 4.2.3, and ``decide_action`` maps the result onto one of the
deterministic actions ``store_fresh``, ``revalidate``, ``serve_stale`` or
``bypass``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"
ACTIONS = frozenset(
    {ACTION_STORE_FRESH, ACTION_REVALIDATE, ACTION_SERVE_STALE, ACTION_BYPASS}
)

_DELTA_SECONDS = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.  Absent or invalid values are ``None``/``False``."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    max_stale: Optional[int] = None
    min_fresh: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False


def _parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return the integer for a valid delta-seconds value, otherwise ``None``."""
    if value is None or not _DELTA_SECONDS.fullmatch(value):
        return None
    return int(value)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value; never raises on malformed input."""
    if not isinstance(header, str):
        return CacheControl()

    delta: dict[str, Optional[int]] = {}
    flags = {
        "no-cache": False,
        "no-store": False,
        "must-revalidate": False,
        "immutable": False,
        "private": False,
        "public": False,
    }
    for part in header.split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        if sep:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
        if name in _DELTA_DIRECTIVES:
            parsed = _parse_delta_seconds(value if sep else None)
            if name in delta and delta[name] != parsed:
                # Conflicting duplicates are invalid: ignore the directive.
                delta[name] = None
            else:
                delta[name] = parsed
        elif name in flags:
            # ``no-cache``/``private`` may carry a field list; any form sets the flag.
            flags[name] = True

    return CacheControl(
        max_age=delta.get("max-age"),
        s_maxage=delta.get("s-maxage"),
        stale_while_revalidate=delta.get("stale-while-revalidate"),
        max_stale=delta.get("max-stale"),
        min_fresh=delta.get("min-fresh"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        must_revalidate=flags["must-revalidate"],
        immutable=flags["immutable"],
        private=flags["private"],
        public=flags["public"],
    )


def parse_age_header(value: Optional[str]) -> Optional[int]:
    """Parse an ``Age`` header value; invalid or negative values return ``None``."""
    if value is None:
        return None
    return _parse_delta_seconds(value.strip())


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires_delta: Optional[int] = None,
) -> Optional[int]:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Precedence: ``s-maxage`` (shared caches only), then ``max-age``, then
    ``expires_delta`` (``Expires`` minus ``Date``, computed by the caller).
    Returns ``None`` when no explicit lifetime is available.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires_delta is not None and expires_delta >= 0:
        return expires_delta
    return None


def current_age(
    *,
    age_header: Optional[str],
    date_value: int,
    response_time: int,
    now: int,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    All timestamps are epoch seconds.  Clock skew that would produce a negative
    interval is clamped to zero.
    """
    apparent_age = max(0, response_time - date_value)
    corrected_age_value = parse_age_header(age_header) or 0
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    lifetime: Optional[int],
    age: int,
) -> str:
    """Return the cache action for a stored or incoming response.

    * ``bypass``: ``no-store`` on either side, or a ``private`` response in a
      shared cache.
    * ``revalidate``: the response or request demands ``no-cache``, the
      response is stale without a usable ``stale-while-revalidate`` window,
      or no freshness information exists.
    * ``serve_stale``: the response is stale but within its
      ``stale-while-revalidate`` window and not ``must-revalidate``.
    * ``store_fresh``: the response is fresh and can be stored and served.
    """
    if request.no_store or response.no_store:
        return ACTION_BYPASS
    if shared and response.private:
        return ACTION_BYPASS
    if response.no_cache or request.no_cache:
        return ACTION_REVALIDATE
    if lifetime is None:
        return ACTION_REVALIDATE

    if request.max_age is not None and age > request.max_age:
        return ACTION_REVALIDATE
    if age < lifetime:
        return ACTION_STORE_FRESH

    staleness = age - lifetime
    swr = response.stale_while_revalidate
    if (
        swr is not None
        and staleness < swr
        and not response.must_revalidate
    ):
        return ACTION_SERVE_STALE
    return ACTION_REVALIDATE
