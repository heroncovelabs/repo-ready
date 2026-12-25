"""RFC 9111 ``Cache-Control`` parsing and freshness decisions.

``parse_cache_control`` turns request or response ``Cache-Control`` field
values into a :class:`CacheControl` record.  Directive names are matched
case-insensitively, quoted arguments are honoured, unknown directives are
ignored and, for repeated directives, the first occurrence wins.  Age
directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
non-negative integers (RFC 9111 section 1.2.2); malformed values are never
raised as errors but are listed in :attr:`CacheControl.invalid`, and a
malformed freshness directive makes the response stale (section 4.2.1).

``freshness_lifetime`` and ``current_age`` implement sections 4.2.1 and
4.2.3, and ``decide`` folds both into one deterministic action:

- ``bypass``: ``no-store`` on the request or response (this takes precedence
  over every other directive), or a ``private`` response in a shared cache;
- ``revalidate``: ``no-cache``, a request ``max-age`` the stored response
  exceeds, or a stale response that may not be served stale;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window (RFC 5861), so it may be served while a
  background revalidation runs.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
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
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Age directives are ``None`` when absent or malformed; the names of
    malformed directives are kept, lower-cased and sorted, in ``invalid``.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Action for a stored response plus the figures it was based on."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def _split_directives(header: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
    parts: list[str] = []
    buf: list[str] = []
    in_quote = escaped = False
    for ch in header:
        if escaped:
            escaped = False
        elif in_quote and ch == "\\":
            escaped = True
        elif ch == '"':
            in_quote = not in_quote
        elif ch == "," and not in_quote:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None or not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one ``Cache-Control`` field value, or several field lines."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)

    fields: dict[str, object] = {}
    invalid: set[str] = set()
    seen: set[str] = set()
    for part in _split_directives(header):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            value = _unquote(raw_value.strip()) if sep else None
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                invalid.add(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(sorted(invalid)))  # type: ignore[arg-type]


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` if absent or malformed."""
    if value is None:
        return None
    return _parse_delta_seconds(value.strip())


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` overrides ``max-age`` in shared caches, which in turn
    overrides ``Expires - Date`` (both given as epoch seconds).  A malformed
    directive that would have applied makes the lifetime zero.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if expires is not None and date is not None:
        return min(max(0, int(expires - date)), MAX_DELTA_SECONDS)
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int | None = None,
) -> int:
    """Current age in seconds of a stored response (RFC 9111 section 4.2.3).

    Times are epoch seconds: when the request was sent, when the response
    was received, the present, and the response ``Date`` header (defaulting
    to ``response_time``).  ``age`` is the parsed ``Age`` header, if any.
    """
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return min(int(corrected_initial_age + resident_time), MAX_DELTA_SECONDS)


def decide(
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    request: CacheControl | None = None,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of ``age`` seconds.

    ``immutable`` responses (RFC 8246) are served while fresh even when the
    request asks for revalidation.  Stale responses are only served within
    ``stale-while-revalidate`` and never under ``must-revalidate``, nor in a
    shared cache under ``proxy-revalidate`` or ``s-maxage``.
    """
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def verdict(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return verdict(BYPASS, "no-store forbids using the cache")
    if shared and response.private:
        return verdict(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return verdict(REVALIDATE, "response no-cache requires revalidation")

    fresh = age < lifetime
    if fresh and response.immutable:
        return verdict(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return verdict(REVALIDATE, "request no-cache requires revalidation")
    if "max-age" in request.invalid or (
        request.max_age is not None and age > request.max_age
    ):
        return verdict(REVALIDATE, "response is older than the request max-age")
    if fresh:
        return verdict(STORE_FRESH, "response is fresh")

    stale_forbidden = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    window = response.stale_while_revalidate
    if not stale_forbidden and window is not None and age < lifetime + window:
        return verdict(SERVE_STALE, "stale response within stale-while-revalidate")
    return verdict(REVALIDATE, "response is stale")
