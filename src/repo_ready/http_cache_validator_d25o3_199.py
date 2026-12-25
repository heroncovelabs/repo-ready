"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or
response ``Cache-Control`` header into a :class:`CacheControl`.  Directive
names are matched case-insensitively, arguments may be tokens or quoted
strings, and commas inside quoted strings (``private="a, b"``) do not split
directives.  When a directive repeats, the first occurrence wins.

The delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must carry a non-negative integer.  A missing,
negative or non-integer argument never raises: the value is left as ``None``
and the directive name is recorded in :attr:`CacheControl.malformed`.  Values
beyond 2**31 are capped at 2**31 as RFC 9111 section 1.2.2 requires.

:func:`freshness_lifetime` and :func:`current_age` follow RFC 9111 sections
4.2.1 and 4.2.3.  :func:`decide` combines them into one of four actions:

``bypass``
    Do not use or store a cached response: ``no-store`` on either side, or a
    ``private`` response in a shared cache.  This takes precedence over
    every other directive.
``store_fresh``
    The stored response is fresh and may be served without contacting the
    origin.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window,
    so it may be served while revalidating in the background.
``revalidate``
    The response must be validated with the origin before it is served.

Invalid freshness information is treated as stale, so a malformed lifetime
directive leads to ``revalidate`` rather than to serving the response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)
_DIRECTIVE_RE = re.compile(r'\s*([^=,\s]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^,]*))?\s*(?:,|$)')
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header."""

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
    malformed: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is not valid.

    Accepts a non-negative ``int`` or a string of ASCII digits, optionally
    wrapped in double quotes.  Values above :data:`MAX_DELTA_SECONDS` are
    capped.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    seen: dict[str, str | None] = {}
    for match in _DIRECTIVE_RE.finditer(header or ""):
        name = match.group(1).lower()
        if name not in seen:
            seen[name] = match.group(2)

    deltas: dict[str, int | None] = {}
    malformed = set()
    for name in _DELTA_DIRECTIVES:
        if name in seen:
            deltas[name] = parse_delta_seconds(seen[name] or "")
            if deltas[name] is None:
                malformed.add(name)

    flags = {name.replace("-", "_"): name in seen for name in _FLAG_DIRECTIVES}
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        malformed=frozenset(malformed),
        **flags,
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    A shared cache prefers ``s-maxage`` over ``max-age``.  A missing or
    malformed lifetime yields ``0``, so the response is immediately stale.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: object = None,
) -> int:
    """Return the stored response's current age in whole seconds.

    Times are seconds since the epoch: when the request was sent, when the
    response arrived, the present, and the response's ``Date`` header.
    ``age`` is the response's ``Age`` header; an invalid value counts as 0.
    """
    age_value = parse_delta_seconds(age) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_header: str | None,
    *,
    age: int,
    shared: bool,
    request_header: str | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given ``age``."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result("bypass", "no-store")
    if shared and response.private:
        return result("bypass", "private response in a shared cache")

    fresh = age < lifetime
    if response.no_cache:
        return result("revalidate", "response no-cache")
    if request.no_cache and not (fresh and response.immutable):
        return result("revalidate", "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result("revalidate", "older than request max-age")
    if fresh:
        return result("store_fresh", "fresh")

    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    window = response.stale_while_revalidate
    if not must_revalidate and window is not None and age < lifetime + window:
        return result("serve_stale", "within stale-while-revalidate")
    return result("revalidate", "stale")
