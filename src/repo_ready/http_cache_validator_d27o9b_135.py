"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively; unknown directives are ignored.  Age directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be RFC 9111
``delta-seconds`` (non-negative integers, optionally quoted).  Malformed
values never raise: the directive name is recorded in
:attr:`CacheControl.malformed` and its value left unset.

``decide`` combines a response's directives, the request's directives and the
stored response's current age into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response offered
  to a shared cache;
- ``revalidate``: the stored response must be validated with the origin;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``store_fresh``: the stored response is fresh and may be served as-is.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

__all__ = [
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """The action chosen for a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: object) -> Optional[int]:
    """Return ``value`` as RFC 9111 delta-seconds, or ``None`` if malformed.

    Accepts non-negative integers and strings of ASCII digits (optionally
    wrapped in double quotes).  Values above :data:`MAX_DELTA_SECONDS` are
    capped to it.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    elif isinstance(value, str):
        text = value.strip()
        if len(text) >= 2 and text[0] == text[-1] == '"':
            text = text[1:-1]
        if not text or not (text.isascii() and text.isdigit()):
            return None
        number = int(text)
    else:
        return None
    if number < 0:
        return None
    return min(number, MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header.

    When a directive repeats, its first occurrence wins.
    """
    values: dict[str, object] = {}
    malformed: set[str] = set()
    for directive in _split_directives(header or ""):
        name, has_value, raw = directive.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            field = _AGE_DIRECTIVES[name]
            if field in values or name in malformed:
                continue
            seconds = parse_delta_seconds(raw) if has_value else None
            if seconds is None:
                malformed.add(name)
            else:
                values[field] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Qualified forms such as no-cache="Set-Cookie" still set the flag.
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, malformed=frozenset(malformed))


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires_delta: Optional[int] = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  ``expires_delta`` (``Expires`` minus ``Date``) is
    used only when neither applies.  A malformed applicable directive makes
    the response stale (lifetime 0), as RFC 9111 recommends.
    """
    if shared:
        if "s-maxage" in response.malformed:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires_delta is not None:
        return max(0, expires_delta)
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: Optional[float] = None,
    age_value: object = None,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch.  ``date_value`` is the response's
    ``Date`` header and ``age_value`` its ``Age`` header; a missing or
    malformed ``Age`` counts as 0.
    """
    apparent_age = 0.0
    if date_value is not None:
        apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (parse_delta_seconds(age_value) or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    response_header: Optional[str],
    request_header: Optional[str] = None,
    *,
    age: int,
    shared: bool,
    expires_delta: Optional[int] = None,
) -> CacheDecision:
    """Choose the cache action for a stored response of current ``age``.

    Rules are applied in order: ``no-store`` (request or response) bypasses
    the cache, as does a ``private`` response in a shared cache; a response
    ``no-cache`` forces revalidation.  A fresh response is served unless the
    request asks for ``no-cache`` or a lower ``max-age`` (``immutable``
    responses ignore both while fresh).  A stale response is served within
    its ``stale-while-revalidate`` window unless the request says
    ``no-cache``; otherwise it is revalidated.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(
        response, shared=shared, expires_delta=expires_delta
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store directive present")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response requires revalidation (no-cache)")

    if lifetime > age:
        if not response.immutable:
            if request.no_cache:
                return result(REVALIDATE, "request asks for revalidation")
            if request.max_age is not None and age > request.max_age:
                return result(REVALIDATE, "age exceeds request max-age")
        return result(STORE_FRESH, "response is fresh")

    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr and not request.no_cache:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
