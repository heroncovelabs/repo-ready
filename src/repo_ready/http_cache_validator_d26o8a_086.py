"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively; the first occurrence of a repeated directive wins, and
unknown directives are ignored.  Delta-seconds arguments (``max-age``,
``s-maxage``, ``stale-while-revalidate``) must be non-negative integers; any
other value is rejected and the directive name is listed in
``CacheControl.invalid`` instead of raising.

``decide`` combines a stored response with an optional request and picks one
deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache; the response must not be stored or served from cache;
- ``store_fresh``: the stored response is fresh and may be served as-is;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``revalidate``: the response must be validated with the origin first.

Malformed freshness directives make a response stale (RFC 9111 §4.2.1).
Qualified ``no-cache="..."`` and ``private="..."`` forms are treated like
their unqualified forms, which is the conservative choice.  Heuristic
freshness is not computed: without explicit freshness information a response
has a lifetime of zero.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "BYPASS",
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

# RFC 9111 §1.2.2: larger delta-seconds values are clamped to 2**31.
_MAX_DELTA_SECONDS = 2**31
_DIGITS = re.compile(r"[0-9]+")

_DELTA_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``invalid`` holds the names of delta-seconds directives whose argument
    was missing or malformed; their attributes stay ``None``.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen cache action and the numbers it was based on."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted-string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = escaped = False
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


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, or return ``None`` if invalid.

    Only non-negative integers (optionally in quoted-string form) are
    accepted; negative, fractional, empty or non-numeric values yield
    ``None``.
    """
    if value is None:
        return None
    text = _unquote(value.strip())
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    if not header:
        return CacheControl()
    fields: dict[str, object] = {}
    invalid: set[str] = set()
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value) if has_value else None
            if seconds is None:
                invalid.add(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=frozenset(invalid))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 §4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; both prefer either
    over ``Expires - Date`` (given as epoch seconds).  A malformed directive
    that would have applied makes the lifetime zero.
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
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 §4.2.3).

    All times are epoch seconds.  A missing ``date`` defaults to
    ``response_time``.  A list-valued ``Age`` header uses its first member,
    and an invalid ``Age`` value is ignored (RFC 9111 §5.1).
    """
    age_value = 0
    if age_header is not None:
        age_value = parse_delta_seconds(age_header.split(",")[0]) or 0
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    age: float,
    *,
    shared: bool,
    request: CacheControl | None = None,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Choose the cache action for ``response`` at the given current ``age``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")

    fresh = lifetime > age
    if fresh and response.immutable:
        return result(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "response is older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")

    # RFC 9111 §5.2.2.10: s-maxage also implies proxy-revalidate.
    if response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    ):
        return result(REVALIDATE, "stale response must be revalidated")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "stale response is within stale-while-revalidate")
    return result(REVALIDATE, "response is stale")
