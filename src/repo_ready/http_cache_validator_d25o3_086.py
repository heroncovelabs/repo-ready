"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively and quoted values are accepted. Age directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be non-negative
integers; malformed values never raise, they are left unset and the directive
name is listed in :attr:`CacheControl.invalid`. When a directive repeats, the
first occurrence wins (RFC 9111 section 4.2.1).

``decide`` combines the response and optional request directives with the
response's current age (see ``current_age``, RFC 9111 section 4.2.3) and
returns one deterministic action, checked in this order:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache;
- ``revalidate``: response ``no-cache``, request ``no-cache`` (unless the
  response is ``immutable`` and fresh), request ``max-age`` exceeded, or a
  stale response outside its ``stale-while-revalidate`` window;
- ``store_fresh``: the response is fresh;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window.

Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
``s-maxage``. No heuristic freshness is applied: a response without a valid
explicit lifetime has a freshness lifetime of zero.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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

# RFC 9111 section 1.2.2: values too large to represent are capped at 2^31.
MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")

# One comma-separated member, keeping commas inside quoted strings.
_MEMBER_RE = re.compile(r'(?:[^,"]|"(?:[^"\\]|\\.)*")+')
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Directives recognised in one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the figures behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...]

    @property
    def is_fresh(self) -> bool:
        return self.current_age < self.freshness_lifetime


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, or return ``None`` if malformed.

    Surrounding whitespace and a single pair of double quotes are tolerated.
    Negative, fractional and non-numeric values are rejected.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    if not _DIGITS_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    ages: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for member in _MEMBER_RE.findall(header or ""):
        name, sep, raw_value = member.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            if name in ages or name in invalid:
                continue
            seconds = parse_delta_seconds(raw_value) if sep else None
            if seconds is None:
                invalid.append(name)
            else:
                ages[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    Shared caches use ``s-maxage`` when present; otherwise ``max-age`` applies.
    Without a valid explicit lifetime the response is immediately stale.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age: int = 0,
) -> int:
    """Compute a stored response's current age (RFC 9111 section 4.2.3).

    All times are seconds since the epoch; ``age`` is the ``Age`` header value.
    """
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    age: int,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given age."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    age = max(0, age)
    lifetime = freshness_lifetime(response, shared=shared)
    reasons = [f"malformed response directive: {name}" for name in response.invalid]
    reasons += [f"malformed request directive: {name}" for name in request.invalid]

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (*reasons, reason))

    if response.no_store:
        return result(BYPASS, "response no-store forbids storing")
    if request.no_store:
        return result(BYPASS, "request no-store forbids storing")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")

    fresh = age < lifetime
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires validation")
    if request.no_cache and not (response.immutable and fresh):
        return result(REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, f"age {age}s exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, f"age {age}s is within lifetime {lifetime}s")

    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness < window:
        return result(
            SERVE_STALE,
            f"stale by {staleness}s, within stale-while-revalidate {window}s",
        )
    return result(REVALIDATE, f"stale by {staleness}s")
