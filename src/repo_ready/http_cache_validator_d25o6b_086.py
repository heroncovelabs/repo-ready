"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

Pure standard library, following RFC 9111 (HTTP Caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).

:func:`parse_cache_control` turns a request or response ``Cache-Control``
field value (or a list of field lines) into a :class:`CacheControl`.
Directive names are matched case-insensitively, quoted arguments may contain
commas, and when a directive repeats the first occurrence wins.  A
delta-seconds directive (``max-age``, ``s-maxage``, ``stale-while-revalidate``,
``stale-if-error``, ``min-fresh``, ``max-stale``) whose argument is missing,
negative or not an integer is never raised as an error: its value stays
``None`` and its name is listed in :attr:`CacheControl.invalid`.  Values
larger than 2**31 are capped at 2**31 (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  A response whose applicable ``s-maxage`` or
``max-age`` is malformed is treated as already stale (lifetime ``0``), as
section 4.2.1 encourages; heuristic freshness is not applied.

:func:`decide` combines both headers into one :class:`CacheDecision` whose
action is one of :class:`CacheAction`, checked in this order:

1. ``bypass`` -- ``no-store`` in the request or response, or a ``private``
   response in a shared cache.
2. ``revalidate`` -- a ``no-cache`` response.
3. While fresh (age below the freshness lifetime): ``revalidate`` when the
   request sends ``no-cache``, a ``max-age`` the age exceeds, or a
   ``min-fresh`` the remaining lifetime does not meet; otherwise
   ``store_fresh``.  An ``immutable`` response ignores the request's
   ``no-cache`` and ``max-age`` while fresh (RFC 8246 section 2.1).
4. Once stale: ``revalidate`` for a request ``no-cache`` or exceeded
   ``max-age``, or when the response forbids serving stale
   (``must-revalidate``; in a shared cache also ``proxy-revalidate`` or
   ``s-maxage``).  Otherwise ``serve_stale`` when the staleness is within
   the request's ``max-stale`` or the response's ``stale-while-revalidate``
   window, and ``revalidate`` beyond it.

Field-qualified ``no-cache`` and ``private`` (``private="Set-Cookie"``) are
treated like their unqualified forms, which is the conservative reading.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum

MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
    "stale-if-error": "stale_if_error",
    "min-fresh": "min_fresh",
}
_FLAG_DIRECTIVES = {
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "immutable": "immutable",
    "public": "public",
    "only-if-cached": "only_if_cached",
    "no-transform": "no_transform",
}


class CacheAction(str, Enum):
    """What a cache should do with a stored response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    min_fresh: int | None = None
    max_stale: int | None = None
    max_stale_any: bool = False
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    only_if_cached: bool = False
    no_transform: bool = False
    invalid: tuple[str, ...] = ()
    extensions: dict[str, str | None] = field(default_factory=dict)


@dataclass(frozen=True)
class CacheDecision:
    """The outcome of :func:`decide`."""

    action: CacheAction
    reason: str
    freshness_lifetime: int
    current_age: float


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative delta-seconds value, or ``None`` when malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    if not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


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
    return [part.strip() for part in parts if part.strip()]


def _field_names(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    names = value.strip().strip('"').split(",")
    return tuple(name.strip().lower() for name in names if name.strip())


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value, or several field lines."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)

    values: dict[str, object] = {}
    invalid: list[str] = []
    extensions: dict[str, str | None] = {}
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, sep, argument = directive.partition("=")
        name = name.strip().lower()
        arg = argument.strip() if sep else None
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(arg)
            if seconds is None:
                invalid.append(name)
            else:
                values[_DELTA_DIRECTIVES[name]] = seconds
        elif name == "max-stale":
            if arg is None:
                values["max_stale_any"] = True
            elif (seconds := parse_delta_seconds(arg)) is None:
                invalid.append(name)
            else:
                values["max_stale"] = seconds
        elif name == "no-cache":
            values["no_cache"] = True
            values["no_cache_fields"] = _field_names(arg)
        elif name == "private":
            values["private"] = True
            values["private_fields"] = _field_names(arg)
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
        else:
            extensions[name] = arg
    return CacheControl(**values, invalid=tuple(invalid), extensions=extensions)


def _coerce(header: CacheControl | str | Iterable[str] | None) -> CacheControl:
    return header if isinstance(header, CacheControl) else parse_cache_control(header)


def freshness_lifetime(
    response: CacheControl | str | Iterable[str] | None,
    *,
    shared: bool = False,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage``, then ``max-age``; a private cache
    ignores ``s-maxage``.  Without either, ``expires - date`` (both epoch
    seconds) is used when given.  A malformed applicable directive, or no
    freshness information at all, yields ``0``.
    """
    cc = _coerce(response)
    if shared:
        if cc.s_maxage is not None:
            return cc.s_maxage
        if "s-maxage" in cc.invalid:
            return 0
    if cc.max_age is not None:
        return cc.max_age
    if "max-age" in cc.invalid:
        return 0
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | int | None = None,
) -> float:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    Times are epoch seconds.  A malformed ``Age`` header is ignored; for a
    list-valued one the first member is used.
    """
    if isinstance(age_header, int):
        age_value = max(0, age_header)
    elif age_header is None:
        age_value = 0
    else:
        age_value = parse_delta_seconds(age_header.split(",")[0]) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl | str | Iterable[str] | None,
    request: CacheControl | str | Iterable[str] | None = None,
    *,
    age: float,
    shared: bool = False,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given age."""
    if age < 0:
        raise ValueError("age must be non-negative")
    res = _coerce(response)
    req = _coerce(request)
    lifetime = freshness_lifetime(res, shared=shared, expires=expires, date=date)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if res.no_store or req.no_store:
        side = "response" if res.no_store else "request"
        return result(CacheAction.BYPASS, f"{side} no-store")
    if shared and res.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if res.no_cache:
        return result(CacheAction.REVALIDATE, "response no-cache")

    exceeds_request_max_age = req.max_age is not None and age > req.max_age
    if age < lifetime:
        if not res.immutable:
            if req.no_cache:
                return result(CacheAction.REVALIDATE, "request no-cache")
            if exceeds_request_max_age:
                return result(CacheAction.REVALIDATE, "older than request max-age")
        if req.min_fresh is not None and lifetime - age < req.min_fresh:
            return result(CacheAction.REVALIDATE, "request min-fresh not met")
        return result(CacheAction.STORE_FRESH, "fresh")

    if req.no_cache:
        return result(CacheAction.REVALIDATE, "request no-cache")
    if exceeds_request_max_age:
        return result(CacheAction.REVALIDATE, "older than request max-age")
    if res.must_revalidate:
        return result(CacheAction.REVALIDATE, "stale with must-revalidate")
    if shared and (res.proxy_revalidate or res.s_maxage is not None):
        return result(
            CacheAction.REVALIDATE, "stale with proxy-revalidate or s-maxage in shared cache"
        )
    staleness = age - lifetime
    if req.max_stale_any or (req.max_stale is not None and staleness <= req.max_stale):
        return result(CacheAction.SERVE_STALE, "within request max-stale")
    swr = res.stale_while_revalidate
    if swr is not None and staleness <= swr:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")
