"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively,
quoted arguments may contain commas, and the first occurrence of a repeated
directive wins. Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; anything else is
recorded in :attr:`CacheControl.malformed` instead of raising, and values
beyond 2**31 are capped as RFC 9111 section 1.2.2 requires.

``current_age`` implements the age calculation of RFC 9111 section 4.2.3,
``freshness_lifetime`` the lifetime selection of section 4.2.1, and
``decide`` folds both into one deterministic action:

- ``bypass``: ``no-store`` on either side, a ``private`` response in a shared
  cache, or an authorized request a shared cache may not reuse (section 3.5);
- ``revalidate``: ``no-cache``, a malformed freshness directive, a request
  ``max-age`` the age exceeds, or a stale response outside its
  ``stale-while-revalidate`` window;
- ``serve_stale``: a stale response within ``stale-while-revalidate``;
- ``store_fresh``: a fresh response that may be stored and reused as is.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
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
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are replaced by 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")
# One directive: a token name, optionally followed by a token or quoted value.
_DIRECTIVE = re.compile(
    r'\s*([^\s,=]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^\s,]*))?\s*(?:,|$)'
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or malformed."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action plus the numbers and reasons behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...]


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a delta-seconds value, or ``None`` if it is not 1*DIGIT."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value without ever raising."""
    deltas: dict[str, int | None] = {}
    flags: dict[str, bool] = {}
    malformed: list[str] = []
    text = header or ""
    pos = 0
    while pos < len(text):
        match = _DIRECTIVE.match(text, pos)
        if match is None:
            # Unparseable fragment: skip to the next comma.
            comma = text.find(",", pos)
            pos = len(text) if comma == -1 else comma + 1
            continue
        pos = match.end()
        name, value = match.group(1).lower(), match.group(2)
        if name in deltas or name in flags or name in malformed:
            continue
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value)
            if seconds is None:
                malformed.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (e.g. private="Set-Cookie") are treated
            # as the unqualified, more restrictive directive.
            flags[name] = True
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache=flags.get("no-cache", False),
        no_store=flags.get("no-store", False),
        immutable=flags.get("immutable", False),
        private=flags.get("private", False),
        public=flags.get("public", False),
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the lifetime in seconds; ``s-maxage`` wins in shared caches.

    A malformed or absent lifetime directive yields 0, so the response is
    treated as stale.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if shared and "s-maxage" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    age_header: str | None,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch. A missing or malformed ``Age`` header
    contributes 0, and clock skew never produces a negative age.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    authorized: bool = False,
) -> CacheDecision:
    """Choose a cache action for ``response`` at ``age`` seconds old."""
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, *reasons: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reasons)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if shared and authorized and not response.public and response.s_maxage is None:
        return result(BYPASS, "authorized request without public or s-maxage")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")
    # A malformed stale-while-revalidate only disables serving stale, and
    # private caches ignore s-maxage entirely.
    ignored = {"stale-while-revalidate"} if shared else {"stale-while-revalidate", "s-maxage"}
    response_bad = [name for name in response.malformed if name not in ignored]
    if response_bad:
        return result(REVALIDATE, f"malformed response {', '.join(response_bad)}")
    if request.malformed:
        return result(REVALIDATE, f"malformed request {', '.join(request.malformed)}")

    fresh = age < lifetime
    if fresh:
        if request.no_cache and not response.immutable:
            return result(REVALIDATE, "request no-cache requires revalidation")
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "age exceeds request max-age")
        return result(STORE_FRESH, "response is fresh")

    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")
    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
