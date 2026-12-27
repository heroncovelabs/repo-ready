"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or
response ``Cache-Control`` field value (a string, or a sequence of field lines)
into a :class:`CacheControl`.  Directive names are matched case-insensitively,
quoted values are unquoted, and the first occurrence of a repeated directive
wins (RFC 9111 section 4.2.1).  The directives understood are ``max-age``,
``s-maxage``, ``stale-while-revalidate``, ``no-cache``, ``no-store``,
``immutable``, ``private`` and ``public``; anything else is ignored.  The
field-name forms ``private="Set-Cookie"`` and ``no-cache="Set-Cookie"`` are
treated as their unqualified forms, which RFC 9111 permits.

Age directives take delta-seconds: a non-negative decimal integer, capped at
2**31 (RFC 9111 section 1.2.2).  A negative, fractional, empty or otherwise
non-integer value never raises; the directive's value is left as ``None`` and
its name is recorded in :attr:`CacheControl.malformed`.  A malformed
``max-age`` (or, for a shared cache, ``s-maxage``) on a response makes the
response stale, as RFC 9111 section 4.2.1 recommends for invalid freshness
information; a malformed request directive is ignored.

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3, and :func:`decide` combines them into one of four
deterministic actions:

``bypass``
    Do not use or store a cached response: the request or response carries
    ``no-store``, or a shared cache sees a ``private`` response.
``store_fresh``
    The response is fresh and may be served from the cache as is.
``revalidate``
    The response must be validated with the origin first: it is stale beyond
    any ``stale-while-revalidate`` window, the response carries ``no-cache``,
    or the request carries ``no-cache`` or a ``max-age`` the current age
    exceeds.  An ``immutable`` fresh response ignores the request-side
    reasons, since it will not change while fresh (RFC 8246).
``serve_stale``
    The response is stale, but within its ``stale-while-revalidate`` window
    (RFC 5861): serve it and revalidate in the background.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

BYPASS = "bypass"
STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
ACTIONS = (BYPASS, STORE_FRESH, REVALIDATE, SERVE_STALE)

MAX_DELTA_SECONDS = 2**31
AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """The directives of one ``Cache-Control`` field value."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str

    @property
    def is_fresh(self) -> bool:
        return self.current_age < self.freshness_lifetime


def _split_directives(value: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in value:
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


def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == text[-1] == '"':
        return text[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return text


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Sequence[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; never raises on bad input."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(line for line in header if isinstance(line, str))

    seen: dict[str, str | None] = {}
    for directive in _split_directives(header):
        name, sep, raw = directive.partition("=")
        name = name.strip().lower()
        if name not in seen:
            seen[name] = _unquote(raw.strip()) if sep else None

    ages: dict[str, int | None] = {}
    malformed: set[str] = set()
    for name in AGE_DIRECTIVES:
        if name not in seen:
            continue
        raw = seen[name]
        ages[name] = parse_delta_seconds(raw) if raw is not None else None
        if ages[name] is None:
            malformed.add(name)

    flags = {name: name in seen for name in FLAG_DIRECTIVES}
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        immutable=flags["immutable"],
        private=flags["private"],
        public=flags["public"],
        malformed=frozenset(malformed),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    ``s-maxage`` applies only to shared caches and overrides ``max-age``;
    otherwise ``max-age`` is used, then ``Expires - Date`` (both as epoch
    seconds).  Without any of these the lifetime is 0: no heuristic
    freshness is applied.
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
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: object = None,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    Times are epoch seconds: when the request was sent, when the response
    arrived, the current time and the response's ``Date``.  ``age`` is the
    ``Age`` header value; an invalid one is ignored (RFC 9111 section 5.1).
    """
    if isinstance(age, str):
        age = age.split(",")[0]
    age_value = parse_delta_seconds(age) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide what a cache should do with a stored response of current ``age``."""
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store:
        return result(BYPASS, "response no-store")
    if request.no_store:
        return result(BYPASS, "request no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")

    if age < lifetime:
        if response.no_cache:
            return result(REVALIDATE, "response no-cache")
        if not response.immutable:
            if request.no_cache:
                return result(REVALIDATE, "request no-cache")
            if request.max_age is not None and age > request.max_age:
                return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "fresh")

    staleness = age - lifetime
    window = response.stale_while_revalidate
    if (
        window is not None
        and staleness <= window
        and not response.no_cache
        and not request.no_cache
    ):
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
