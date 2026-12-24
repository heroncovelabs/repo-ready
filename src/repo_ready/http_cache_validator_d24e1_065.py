"""Parse Cache-Control headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or
response ``Cache-Control`` field value into a :class:`CacheControl`.
Directive names are matched case-insensitively, quoted values are unquoted,
and commas inside quoted strings (``private="Set-Cookie, Vary"``) do not split
directives.  When a directive repeats, its first occurrence is used
(RFC 9111 section 4.2.1).

The delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers.  A missing,
negative or non-integer value is never raised as an error: the directive is
left unset and its name is recorded in :attr:`CacheControl.malformed`.
Values above 2**31 are clamped to 2**31 as RFC 9111 section 1.2.2 allows.

:func:`freshness_lifetime` and :func:`current_age` follow RFC 9111 sections
4.2.1 and 4.2.3.  :func:`decide_cache_action` combines them into one of four
actions, checked in this order:

``bypass``
    ``no-store`` on the request or the response, ``private`` in a shared
    cache, or a request carrying ``Authorization`` to a shared cache when the
    response lacks ``public``, ``s-maxage`` and ``must-revalidate``.
``revalidate``
    Response ``no-cache``; a malformed applicable freshness directive (the
    response is then treated as stale); request ``no-cache`` or a request
    ``max-age`` the current age exceeds, unless the response is fresh and
    ``immutable``; or a stale response outside its
    ``stale-while-revalidate`` window or marked ``must-revalidate`` (or
    ``proxy-revalidate`` in a shared cache).
``store_fresh``
    The stored response is fresh and may be served as is.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window:
    serve it and revalidate in the background.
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
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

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
_DIRECTIVE_RE = re.compile(r'(?:[^,"]|"(?:[^"\\]|\\.)*")+')
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; unset delta-seconds are ``None``."""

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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action with the figures and reason behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer for *value*, or ``None`` if malformed."""
    if value is None:
        return None
    text = _unquote(value)
    if not _DIGITS_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control field value; never raises on bad input."""
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    seen: set[str] = set()
    for match in _DIRECTIVE_RE.finditer(header or ""):
        name, sep, raw_value = match.group().partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value) if sep else None
            if seconds is None:
                malformed.append(name)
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
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        malformed=tuple(malformed),
    )


def _as_cache_control(value: CacheControl | str | None) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def freshness_lifetime(
    response: CacheControl | str | None, *, shared: bool
) -> int | None:
    """Return the response's freshness lifetime in seconds.

    A shared cache prefers ``s-maxage`` over ``max-age``.  Without either
    directive the lifetime is 0.  ``None`` means the applicable directive is
    malformed, so the response must be treated as stale.
    """
    cc = _as_cache_control(response)
    if shared and "s-maxage" in cc.malformed:
        return None
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if "max-age" in cc.malformed:
        return None
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age: str | None = None,
) -> int:
    """Return the current age in seconds per RFC 9111 section 4.2.3.

    Times are epoch seconds.  *date* is the response's ``Date`` (defaults to
    *response_time*) and *age* its raw ``Age`` field value; a malformed
    ``Age`` is ignored and counts as 0.
    """
    age_value = parse_delta_seconds(age) or 0
    date_value = response_time if date is None else date
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    response: CacheControl | str | None,
    *,
    age: int,
    shared: bool,
    request: CacheControl | str | None = None,
    authorization: bool = False,
) -> CacheDecision:
    """Decide how a cache handles a stored *response* of current *age*."""
    resp = _as_cache_control(response)
    req = _as_cache_control(request)
    lifetime = freshness_lifetime(resp, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime or 0, age, reason)

    if req.no_store or resp.no_store:
        return result(BYPASS, "no-store forbids caching")
    if shared and resp.private:
        return result(BYPASS, "private response in a shared cache")
    if (
        shared
        and authorization
        and not (resp.public or resp.must_revalidate or resp.s_maxage is not None)
    ):
        return result(BYPASS, "authorized request without explicit permission")
    if resp.no_cache:
        return result(REVALIDATE, "response no-cache requires validation")
    if lifetime is None:
        return result(REVALIDATE, "malformed freshness directive")

    fresh = age < lifetime
    if fresh and resp.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if req.no_cache:
        return result(REVALIDATE, "request no-cache requires validation")
    if req.max_age is not None and age > req.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    if resp.must_revalidate or (shared and resp.proxy_revalidate):
        return result(REVALIDATE, "stale response must be revalidated")
    swr = resp.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
