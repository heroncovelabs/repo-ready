"""RFC 9111 ``Cache-Control`` parser and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value.  Directive names are matched
case-insensitively.  Malformed delta-second values (negative, non-integer or
missing) are dropped and their names are recorded in ``CacheControl.invalid``
instead of raising.

``freshness_lifetime`` returns the freshness lifetime for a shared or a
private cache (``s-maxage`` only applies to shared caches), ``current_age``
implements the age calculation of RFC 9111 section 4.2.3, and
``decide_action`` returns one of the deterministic actions ``store_fresh``,
``revalidate``, ``serve_stale`` or ``bypass``.

Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Tuple

__all__ = [
    "ACTIONS",
    "BYPASS",
    "CacheControl",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide_action",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_SECONDS = re.compile(r"[0-9]+")

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.  Missing directives are ``None``/``False``."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: Tuple[str, ...] = field(default_factory=tuple)


def _parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return the integer for a non-negative delta-seconds value, else ``None``."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    if not _DELTA_SECONDS.fullmatch(text):
        return None
    return int(text)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    ``None``, an empty string or a non-string value yields an empty
    :class:`CacheControl`.  Unknown directives are ignored.  Malformed
    delta-second directives are dropped and listed in ``invalid``.
    """
    if not isinstance(header, str) or not header.strip():
        return CacheControl()

    values = {}
    flags = set()
    invalid = []
    for raw in header.split(","):
        token = raw.strip()
        if not token:
            continue
        name, sep, value = token.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            parsed = _parse_delta_seconds(value) if sep else None
            if parsed is None:
                invalid.append(name)
            elif name not in values:
                values[name] = parsed
        elif name in _FLAG_DIRECTIVES:
            # ``no-cache="Set-Cookie"`` and ``private="x"`` carry a field-name
            # qualifier; the directive itself still applies.
            flags.add(name)

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
    )


def parse_age_header(value: Optional[str]) -> Optional[int]:
    """Parse an ``Age`` header.  Returns ``None`` when absent or malformed."""
    if not isinstance(value, str):
        return None
    return _parse_delta_seconds(value)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response.

    A shared cache uses ``s-maxage`` when present and otherwise ``max-age``.
    A private cache ignores ``s-maxage``.  Without either directive the
    lifetime is ``0`` (no heuristic freshness is applied).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    age_header: Optional[str],
    date: Optional[float],
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``date``, ``request_time``, ``response_time`` and ``now`` are epoch seconds.
    A missing or malformed ``Age`` header counts as ``0``.  The result is
    never negative.
    """
    age_value = parse_age_header(age_header) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0.0, corrected_initial_age + resident_time)


def decide_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: float,
) -> str:
    """Return the cache action for a stored response.

    Rules, in order:

    1. ``no-store`` on the request or the response wins: ``bypass``.
    2. A ``private`` response is never stored in a shared cache: ``bypass``.
    3. ``no-cache`` on the request or the response: ``revalidate``.
    4. Fresh (``age`` below the lifetime, where a request ``max-age`` can
       lower the lifetime): ``store_fresh``.
    5. Stale but within ``stale-while-revalidate`` of the response: ``serve_stale``.
    6. Otherwise: ``revalidate``.
    """
    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE

    lifetime = freshness_lifetime(response, shared=shared)
    if request.max_age is not None:
        lifetime = min(lifetime, request.max_age)
    if age < lifetime:
        return STORE_FRESH

    swr = response.stale_while_revalidate or 0
    if swr and age - lifetime < swr:
        return SERVE_STALE
    return REVALIDATE
