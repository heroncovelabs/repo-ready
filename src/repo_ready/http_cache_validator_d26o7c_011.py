"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

Implements the parts of RFC 9111 (HTTP Caching) needed to answer "can this
stored response be reused?", plus the ``stale-while-revalidate`` (RFC 5861)
and ``immutable`` (RFC 8246) extensions:

* :func:`parse_cache_control` turns a request or response header value into a
  :class:`CacheControl`.  Directive names are matched case-insensitively,
  quoted arguments are accepted, and the first occurrence of a repeated
  directive wins (RFC 9111 §4.2.1).  Malformed delta-seconds arguments
  (negative, fractional, empty, non-numeric) never raise; the directive name is
  recorded in :attr:`CacheControl.invalid` instead.
* :func:`freshness_lifetime` and :func:`current_age` implement RFC 9111 §4.2.1
  and §4.2.3.  A response whose ``max-age`` (or, for shared caches,
  ``s-maxage``) is malformed is treated as already stale, as §4.2.1 encourages.
* :func:`decide` combines both into one deterministic :class:`CacheAction`.

All times are plain numbers of seconds (e.g. POSIX timestamps), which keeps the
engine free of clock and date-parsing concerns.  Heuristic freshness is not
computed: a response without explicit freshness information has a lifetime of
zero.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass

# RFC 9111 §1.2.2: delta-seconds larger than this are capped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")


@dataclass(frozen=True)
class CacheControl:
    """Directives of one ``Cache-Control`` header value.

    Delta-seconds directives are ``None`` when absent or malformed; malformed
    ones are additionally listed in :attr:`invalid`.  Qualified forms such as
    ``private="Set-Cookie"`` set the boolean like the unqualified form, which
    RFC 9111 §5.2.2.4 and §5.2.2.7 note is how caches commonly handle them.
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
    invalid: tuple[str, ...] = ()


class CacheAction(str, enum.Enum):
    """What a cache should do with a stored response for the current request."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheDecision:
    action: CacheAction
    freshness_lifetime: float
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer number of seconds, or ``None`` if malformed."""
    if value is None:
        return None
    value = _unquote(value.strip())
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or ``""`` yields defaults."""
    seen: dict[str, str | None] = {}
    for part in _split_directives(header or ""):
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        if name and name not in seen:
            seen[name] = value.strip() if sep else None

    deltas: dict[str, int | None] = {}
    invalid: list[str] = []
    for name in _DELTA_DIRECTIVES:
        if name in seen:
            deltas[name] = parse_delta_seconds(seen[name])
            if deltas[name] is None:
                invalid.append(name)

    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in seen,
        no_store="no-store" in seen,
        must_revalidate="must-revalidate" in seen,
        proxy_revalidate="proxy-revalidate" in seen,
        immutable="immutable" in seen,
        private="private" in seen,
        public="public" in seen,
        invalid=tuple(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> float:
    """Freshness lifetime in seconds (RFC 9111 §4.2.1).

    Precedence: ``s-maxage`` (shared caches only), then ``max-age``, then
    ``expires - date``.  A malformed ``max-age``/``s-maxage`` that would have
    applied makes the response stale (lifetime 0) rather than falling through.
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
        return max(0, expires - date)
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | None = None,
) -> float:
    """Current age in seconds of a stored response (RFC 9111 §4.2.3).

    ``request_time``/``response_time`` are when the cache sent the request and
    received the response; ``date`` is the response's ``Date`` header value.
    A missing or malformed ``Age`` header counts as zero.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0, response_time - date)
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response_cache_control: str | None,
    *,
    current_age: float,
    shared: bool,
    request_cache_control: str | None = None,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache handles a stored response.

    Rules, first match wins:

    1. ``no-store`` in request or response, or ``private`` in a shared cache:
       ``bypass``.
    2. Response ``no-cache``: ``revalidate``.
    3. Fresh and ``immutable``: ``store_fresh`` even if the request asks for
       revalidation (a reload, RFC 8246 §2).
    4. Request ``no-cache``, or request ``max-age`` exceeded: ``revalidate``.
    5. Fresh (``current_age < lifetime``): ``store_fresh``.
    6. Stale but inside the ``stale-while-revalidate`` window and not bound by
       ``must-revalidate`` (or, in shared caches, ``proxy-revalidate`` or
       ``s-maxage``, RFC 9111 §5.2.2.10): ``serve_stale``.
    7. Otherwise: ``revalidate``.
    """
    response = parse_cache_control(response_cache_control)
    request = parse_cache_control(request_cache_control)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if response.no_store or request.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(CacheAction.REVALIDATE, "response no-cache")

    fresh = current_age < lifetime
    if fresh and response.immutable:
        return result(CacheAction.STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(CacheAction.REVALIDATE, "request no-cache")
    if "max-age" in request.invalid:
        return result(CacheAction.REVALIDATE, "malformed request max-age")
    if request.max_age is not None and current_age > request.max_age:
        return result(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")

    must_revalidate = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    window = response.stale_while_revalidate or 0
    if not must_revalidate and current_age < lifetime + window:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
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
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value
