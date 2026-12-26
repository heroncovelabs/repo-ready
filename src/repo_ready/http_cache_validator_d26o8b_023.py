"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

The rules follow RFC 9111 (HTTP Caching) plus the ``immutable`` extension of
RFC 8246 and ``stale-while-revalidate`` from RFC 5861.

Parsing
-------
:func:`parse_cache_control` understands ``max-age``, ``s-maxage``,
``stale-while-revalidate``, ``no-cache``, ``no-store``, ``immutable``,
``private`` and ``public``.  Directive names are matched case-insensitively,
quoted values are unquoted, commas inside quoted strings do not split
directives and unknown directives are ignored.  When a directive repeats, the
first occurrence wins.

Age directives take ``delta-seconds``: one or more ASCII digits.  A missing,
empty, negative or non-integer value never raises; the directive name is
recorded in :attr:`CacheControl.invalid` and its value stays ``None``.  Values
above ``2**31`` are clamped to ``2**31`` as RFC 9111 section 1.2.2 requires.

Decisions
---------
:func:`decide` returns one of four actions:

``bypass``
    ``no-store`` appears on the request or the response, or a shared cache
    sees a ``private`` response.  ``no-store`` takes precedence over every
    other directive.
``revalidate``
    The request or response carries ``no-cache``, the response is stale and
    not covered by ``stale-while-revalidate``, or the response is older than
    the request's ``max-age`` (an ``immutable`` response that is still fresh
    ignores the request's ``max-age``).
``store_fresh``
    The stored response is fresh and may be served without contacting the
    origin.
``serve_stale``
    The response is stale but its age is still inside the
    ``stale-while-revalidate`` window, so it may be served while the cache
    revalidates in the background.

A response whose selected freshness directive is malformed is treated as
already stale (freshness lifetime ``0``), per RFC 9111 section 4.2.1.

Only the Python standard library is used; results are fully deterministic.
"""

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DELTA_SECONDS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to freshness decisions."""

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
    """Outcome of :func:`decide`: the action plus the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split a header on commas that are not inside a quoted string."""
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


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None or not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` field value."""
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        value = raw_value.strip() if sep else None
        if value is not None and len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if name in _DELTA_DIRECTIVES:
            if name in deltas or name in invalid:
                continue
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name qualified forms (no-cache="Set-Cookie") are treated
            # as their unqualified, more conservative counterparts.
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
        invalid=tuple(invalid),
    )


def parse_age(value: str | None) -> int:
    """Parse an ``Age`` header; invalid values are ignored and count as ``0``.

    Per RFC 9111 section 5.1 only the first list member is used.
    """
    if value is None:
        return 0
    seconds = _parse_delta_seconds(value.split(",", 1)[0].strip())
    return 0 if seconds is None else seconds


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; either beats
    ``Expires - Date``.  A malformed selected directive yields ``0`` (stale),
    as does a response with no explicit freshness information.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: str | None = None,
) -> int:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    Times are seconds since the epoch: when the request was sent, when the
    response arrived, the present moment and the response ``Date`` header
    (defaulting to ``response_time``).  ``age`` is the raw ``Age`` header.
    """
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = parse_age(age) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    age: int,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache should answer a request from a stored response.

    ``age`` is the stored response's current age (see :func:`current_age`);
    ``expires`` and ``date`` are the response's ``Expires`` and ``Date``
    headers as epoch seconds, used only without ``max-age``/``s-maxage``.
    """
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)
    age = max(0, age)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")

    if age < lifetime:
        if (
            request.max_age is not None
            and age > request.max_age
            and not response.immutable
        ):
            return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "fresh")

    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
