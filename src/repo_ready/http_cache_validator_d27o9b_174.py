"""Parse HTTP ``Cache-Control`` headers and decide cache actions (RFC 9111).

:func:`parse_cache_control` turns a request or response ``Cache-Control``
field value into a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted values are accepted, unknown directives are
ignored and, when a directive repeats, its first occurrence wins
(RFC 9111 §4.2.1).  Delta-seconds values that are missing, negative or not
integers are never raised as errors: the directive is left unset and its name
is recorded in :attr:`CacheControl.invalid`.

:func:`freshness_lifetime` (§4.2.1) and :func:`current_age` (§4.2.3) implement
the RFC calculations, and :func:`evaluate` combines them into one
deterministic :class:`CacheAction` for a shared or private cache.  A response
whose freshness directive is malformed is treated as stale, as §4.2.1
recommends.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass

# RFC 9111 §1.2.2: delta-seconds larger than 2^31 are capped at 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_DIRECTIVE_RE = re.compile(
    r"""\s*([^\s=,"]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^,]*))?\s*(?:,|$)"""
)
_DELTA_DIRECTIVES = {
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


class CacheAction(str, enum.Enum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    action: CacheAction
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer delta-seconds value, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; never raises on malformed input."""
    fields: dict[str, object] = {}
    invalid: set[str] = set()
    seen: set[str] = set()
    for match in _DIRECTIVE_RE.finditer(header or ""):
        name, value = match.group(1).lower(), match.group(2)
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value)
            if seconds is None:
                invalid.add(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (e.g. no-cache="Set-Cookie") are handled
            # conservatively by applying the directive to the whole response.
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=frozenset(invalid))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 §4.2.1).

    ``s-maxage`` overrides ``max-age`` for shared caches only, and both
    override ``Expires - Date``.  Malformed freshness directives, or no
    freshness information at all, yield ``0`` (stale).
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
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age: str | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 §4.2.3).

    ``age`` is the raw ``Age`` header value; a malformed one is ignored.
    """
    age_value = parse_delta_seconds(age) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def evaluate(
    response: CacheControl,
    *,
    shared: bool,
    current_age: float,
    request: CacheControl | None = None,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide what a cache should do with a stored response.

    Precedence: ``no-store`` (request or response) and ``private`` in a shared
    cache bypass the cache; response ``no-cache`` forces revalidation; a fresh
    response is served unless the request asks for revalidation (``no-cache``
    or an exceeded ``max-age``), which ``immutable`` overrides while fresh; a
    stale response within its ``stale-while-revalidate`` window is served
    stale; anything else is revalidated.
    """
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def decide(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if response.no_store or request.no_store:
        return decide(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return decide(CacheAction.BYPASS, "private response in shared cache")
    if response.no_cache:
        return decide(CacheAction.REVALIDATE, "response no-cache")

    fresh = current_age < lifetime
    if fresh:
        if response.immutable:
            return decide(CacheAction.STORE_FRESH, "fresh and immutable")
        if request.no_cache:
            return decide(CacheAction.REVALIDATE, "request no-cache")
        if request.max_age is not None and current_age > request.max_age:
            return decide(CacheAction.REVALIDATE, "older than request max-age")
        return decide(CacheAction.STORE_FRESH, "fresh")

    window = response.stale_while_revalidate
    if window is not None and current_age - lifetime <= window and not request.no_cache:
        return decide(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return decide(CacheAction.REVALIDATE, "stale")
