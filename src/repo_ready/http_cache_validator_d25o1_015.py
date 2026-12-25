"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively; ``max-age``, ``s-maxage`` and ``stale-while-revalidate``
take delta-seconds values.  A delta-seconds value that is missing, negative,
non-integer or repeated is never raised as an error: the directive is dropped
and its name is listed in :attr:`CacheControl.malformed`.

``evaluate_cache`` combines the parsed headers with response timing to compute
the freshness lifetime (RFC 9111 section 4.2.1), the current age (section
4.2.3) and one deterministic action, checked in this order:

- ``bypass``: the request or response carries ``no-store``, or a shared cache
  sees a ``private`` response;
- ``revalidate``: the response carries ``no-cache``; or it is fresh but the
  request asks for ``no-cache`` or a ``max-age`` below the current age (an
  ``immutable`` response stays usable while fresh); or it is stale and
  cannot be served stale;
- ``store_fresh``: the response is fresh;
- ``serve_stale``: the response is stale by no more than its
  ``stale-while-revalidate`` window, the request does not ask for
  ``no-cache``, and the cache is not a shared cache honouring ``s-maxage``
  (which implies ``proxy-revalidate``).

A malformed ``max-age`` (or ``s-maxage`` in a shared cache) makes the response
stale, as RFC 9111 section 4.2.1 encourages for invalid freshness information.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2**31.
_DELTA_SECONDS_MAX = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")

# One directive: runs of non-comma characters or quoted strings (which may
# themselves contain commas, as in ``no-cache="Set-Cookie, Vary"``).
_DIRECTIVE_RE = re.compile(r'(?:[^,"]|"(?:\\.|[^"\\])*")+')


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed.

    A single pair of surrounding double quotes is tolerated, as RFC 9111
    section 5.2 asks recipients to accept the quoted form.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text.isascii() or not text.isdigit():
        return None
    return min(int(text), _DELTA_SECONDS_MAX)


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
    malformed: tuple[str, ...] = ()


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    Unknown directives are ignored.  Malformed or repeated delta-seconds
    directives are dropped and reported in :attr:`CacheControl.malformed`.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("header must be a string or None")

    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for match in _DIRECTIVE_RE.finditer(header):
        name, sep, raw_value = match.group().partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value if sep else None)
            if name in deltas or seconds is None:
                deltas[name] = None
                if name not in malformed:
                    malformed.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)

    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> float:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Without either, ``expires - date`` is used.  Missing
    or malformed freshness information yields ``0`` (stale).
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0.0, expires - date)
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch.  A malformed ``Age`` header counts as
    zero; a missing ``Date`` gives an apparent age of zero.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`evaluate_cache`."""

    action: str
    freshness_lifetime: float
    current_age: float
    reasons: tuple[str, ...]

    @property
    def fresh(self) -> bool:
        return self.current_age < self.freshness_lifetime


def evaluate_cache(
    response_header: str | None,
    *,
    request_header: str | None = None,
    shared: bool = False,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    expires: float | None = None,
    age_header: str | None = None,
) -> CacheDecision:
    """Decide what a ``shared`` or private cache should do with a response."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age_header=age_header,
    )
    reasons = [f"malformed {name} directive ignored" for name in (*response.malformed, *request.malformed)]

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (*reasons, reason))

    if response.no_store or request.no_store:
        return decide(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return decide(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return decide(REVALIDATE, "response no-cache requires revalidation")

    if age < lifetime:
        if not response.immutable:
            if request.no_cache:
                return decide(REVALIDATE, "request no-cache requires revalidation")
            if request.max_age is not None and age > request.max_age:
                return decide(REVALIDATE, f"current age {age:g}s exceeds request max-age {request.max_age}s")
        return decide(STORE_FRESH, f"current age {age:g}s is within freshness lifetime {lifetime:g}s")

    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is None or staleness > window:
        return decide(REVALIDATE, f"response is stale by {staleness:g}s")
    if request.no_cache:
        return decide(REVALIDATE, "request no-cache forbids serving stale")
    if shared and response.s_maxage is not None:
        return decide(REVALIDATE, "s-maxage forbids a shared cache from serving stale")
    return decide(SERVE_STALE, f"stale by {staleness:g}s, within stale-while-revalidate {window}s")
