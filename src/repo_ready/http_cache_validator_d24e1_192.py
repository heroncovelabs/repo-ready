"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively; delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative ASCII integers.  Malformed
arguments never raise: the directive is dropped and its name is recorded in
:attr:`CacheControl.invalid`.  Responses with invalid freshness information
are treated as stale, as RFC 9111 section 4.2.1 encourages.

``current_age`` implements the age calculation of RFC 9111 section 4.2.3,
``freshness_lifetime`` that of section 4.2.1, and ``decide`` folds them into
one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache; the response must not be stored or reused;
- ``revalidate``: ``no-cache``, a stale response, or a request ``max-age``
  the stored response is too old for;
- ``serve_stale``: stale, but inside the ``stale-while-revalidate`` window
  (RFC 5861) and not forbidden by ``must-revalidate``/``proxy-revalidate``;
- ``store_fresh``: the stored response is fresh and may be reused as is.

Only the Python standard library is used.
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
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds overflowing this are capped to it.
_MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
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


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds directives are ``None`` when absent or malformed; the
    names of malformed directives are listed in ``invalid``.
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
    """The action a cache should take, with the inputs that led to it."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    quoted = escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == "," and not quoted:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; never raises on bad input.

    Unknown directives are ignored.  When a delta-seconds directive repeats,
    the first occurrence wins (RFC 9111 section 4.2.1).
    """
    if not header:
        return CacheControl()
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for directive in _split_directives(header):
        name, sep, value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if name in deltas or name in invalid:
                continue
            seconds = _parse_delta_seconds(value if sep else None)
            if seconds is None:
                invalid.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (``private="Set-Cookie"``) are accepted
            # but treated as the unqualified directive.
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
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage``, then ``max-age``, then ``expires`` minus
    ``date`` (both epoch seconds).  Invalid freshness information, or none at
    all, yields 0 so the response is treated as stale.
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
    age: str | int | None = None,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    Times are epoch seconds.  ``age`` is the ``Age`` header value; a malformed
    or negative one is ignored.  ``date`` defaults to ``response_time``.
    """
    if isinstance(age, int) and not isinstance(age, bool):
        age = str(age)
    age_value = _parse_delta_seconds(age if isinstance(age, str) else None) or 0
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    shared: bool,
    age: int,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache handles a stored response of the given ``age``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = age < lifetime
    # RFC 8246: an immutable response is not revalidated while fresh, even
    # when the client asks for it (e.g. a reload sending no-cache).
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache")
    if "max-age" in request.invalid:
        return result(REVALIDATE, "malformed request max-age")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    if response.must_revalidate or (shared and response.proxy_revalidate):
        return result(REVALIDATE, "stale and must revalidate")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
