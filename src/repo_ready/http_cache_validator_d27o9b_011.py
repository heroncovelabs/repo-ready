"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parseCacheControl` turns a ``Cache-Control``
header value into a :class:`CacheDirectives` record, and :func:`decideCacheAction`
combines request and response directives with the response timing to choose
one of the actions in :data:`ACTIONS`:

- ``store_fresh``: store the response and serve it, it is still fresh;
- ``revalidate``: the stored response must be checked with the origin;
- ``serve_stale``: the response is stale but may be served while it is
  revalidated in the background (``stale-while-revalidate``);
- ``bypass``: do not use or store the response at all.

Directives are matched case-insensitively.  Malformed delta-seconds values
(negative, non-integer, empty) are ignored rather than raising, as RFC 9111
section 4.2.1 requires for invalid ages; the directive is then treated as
absent.  Structural problems in a header that cannot be tokenised raise
:class:`ValueError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "CacheDirectives",
    "CacheDecision",
    "parseCacheControl",
    "computeCurrentAge",
    "computeFreshnessLifetime",
    "decideCacheAction",
    "parse_cache_control",
    "decide_cache_action",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_RE = re.compile(r"[0-9]+")
_TOKEN_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")


@dataclass(frozen=True)
class CacheDirectives:
    """Parsed Cache-Control directives.

    Delta-second fields are ``int`` when present and valid, otherwise ``None``.
    ``private`` and ``no_cache`` hold the optional field-name lists (lower
    cased) when given as ``private="..."``; a bare directive sets the flag
    with an empty tuple.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    public: bool = False
    only_if_cached: bool = False
    no_transform: bool = False
    malformed: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decideCacheAction`."""

    action: str
    freshness_lifetime: int
    current_age: int
    shared: bool
    reason: str


_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
    "stale-if-error": "stale_if_error",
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


def _split_directives(header: str) -> list[str]:
    """Split on commas outside quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quote = False
    escape = False
    for char in header:
        if escape:
            buf.append(char)
            escape = False
        elif in_quote and char == "\\":
            buf.append(char)
            escape = True
        elif char == '"':
            buf.append(char)
            in_quote = not in_quote
        elif char == "," and not in_quote:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(char)
    if in_quote:
        raise ValueError("unterminated quoted-string in Cache-Control")
    parts.append("".join(buf))
    return parts


def _field_names(value: str) -> tuple[str, ...]:
    return tuple(name.strip().lower() for name in value.split(",") if name.strip())


def parseCacheControl(header: str | None) -> CacheDirectives:
    """Parse a Cache-Control header value; ``None`` or empty yields no directives.

    Raises :class:`TypeError` for a non-string input and :class:`ValueError`
    for an unterminated quoted-string.  Invalid delta-seconds are recorded in
    ``malformed`` and otherwise ignored.
    """
    if header is None:
        return CacheDirectives()
    if not isinstance(header, str):
        raise TypeError(f"Cache-Control must be a string, got {type(header).__name__}")
    values: dict[str, object] = {}
    malformed: list[str] = []
    for raw in _split_directives(header):
        item = raw.strip()
        if not item:
            continue
        name, has_value, value = item.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if not _TOKEN_RE.fullmatch(name):
            malformed.append(item)
            continue
        if has_value and len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            value = value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        if name in _DELTA_DIRECTIVES:
            if has_value and _DELTA_RE.fullmatch(value):
                if name not in values:
                    values[name] = int(value)
            else:
                malformed.append(item)
        elif name in ("no-cache", "private"):
            key = "no_cache" if name == "no-cache" else "private"
            if has_value:
                names = _field_names(value)
                if key == "no_cache":
                    values.setdefault("no_cache_fields", names)
                else:
                    values.setdefault("private_fields", names)
            values.setdefault(key, True)
        elif name in _FLAG_DIRECTIVES and not has_value:
            values.setdefault(_FLAG_DIRECTIVES[name], True)
        else:
            if not has_value and name not in _FLAG_DIRECTIVES:
                continue
            malformed.append(item)
    return CacheDirectives(
        max_age=values.get("max-age") if "max-age" in values else None,
        s_maxage=values.get("s-maxage") if "s-maxage" in values else None,
        stale_while_revalidate=values.get("stale-while-revalidate") if "stale-while-revalidate" in values else None,
        stale_if_error=values.get("stale-if-error") if "stale-if-error" in values else None,
        no_cache=bool(values.get("no_cache", False)),
        no_cache_fields=tuple(values.get("no_cache_fields", ())),
        no_store=bool(values.get("no_store", False)),
        must_revalidate=bool(values.get("must_revalidate", False)),
        proxy_revalidate=bool(values.get("proxy_revalidate", False)),
        immutable=bool(values.get("immutable", False)),
        private=bool(values.get("private", False)),
        private_fields=tuple(values.get("private_fields", ())),
        public=bool(values.get("public", False)),
        only_if_cached=bool(values.get("only_if_cached", False)),
        no_transform=bool(values.get("no_transform", False)),
        malformed=tuple(malformed),
    )


def _non_negative(name: str, value: int | str | None) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError(f"{name} must be an integer or digit string, got {type(value).__name__}")
    if isinstance(value, str):
        if not _DELTA_RE.fullmatch(value):
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        return int(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def computeCurrentAge(
    age_header: int | str | None,
    date_value: int,
    response_time: int,
    request_time: int,
    now: int,
) -> int:
    """Compute the current age in seconds per RFC 9111 section 4.2.3.

    ``age_header`` is the ``Age`` field value (``None`` if absent); the other
    timestamps are whole seconds.  Negative or non-numeric ages are treated as
    zero.  Raises :class:`ValueError` if ``now`` precedes ``request_time`` or
    ``response_time`` precedes ``request_time``.
    """
    for name, value in (("date_value", date_value), ("response_time", response_time),
                        ("request_time", request_time), ("now", now)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer timestamp")
    if response_time < request_time:
        raise ValueError("response_time must not precede request_time")
    if now < response_time:
        raise ValueError("now must not precede response_time")
    try:
        apparent_age = max(0, response_time - date_value)
    except TypeError:  # pragma: no cover - defensive
        apparent_age = 0
    response_delay = response_time - request_time
    corrected_age_value = 0
    if age_header is not None:
        try:
            corrected_age_value = _non_negative("age_header", age_header)
        except (ValueError, TypeError):
            corrected_age_value = 0
    corrected_initial_age = max(apparent_age, corrected_age_value + response_delay)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def computeFreshnessLifetime(directives: CacheDirectives, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response.

    A shared cache uses ``s-maxage`` when present, overriding ``max-age``.
    A private cache ignores ``s-maxage``.  Absent or invalid lifetimes yield 0.
    """
    if not isinstance(directives, CacheDirectives):
        raise TypeError("directives must be a CacheDirectives")
    if shared and directives.s_maxage is not None:
        return directives.s_maxage
    if directives.max_age is not None:
        return directives.max_age
    return 0


def decideCacheAction(
    response: CacheDirectives,
    *,
    shared: bool,
    current_age: int,
    request: CacheDirectives | None = None,
    authorized: bool = True,
) -> CacheDecision:
    """Choose the cache action for a stored or incoming response.

    Precedence: a ``no-store`` on either side bypasses; a shared cache bypasses
    a ``private`` response and an unauthorised request (``authorized=False``)
    bypasses responses that are not ``public``; a ``no-cache`` or request
    ``no-cache`` forces revalidation; a fresh response is stored fresh; a
    stale response within its ``stale-while-revalidate`` window is served
    stale; anything else revalidates.
    """
    if not isinstance(response, CacheDirectives):
        raise TypeError("response must be a CacheDirectives")
    if request is not None and not isinstance(request, CacheDirectives):
        raise TypeError("request must be a CacheDirectives or None")
    if isinstance(current_age, bool) or not isinstance(current_age, int):
        raise TypeError("current_age must be an integer")
    if current_age < 0:
        raise ValueError("current_age must be non-negative")
    lifetime = computeFreshnessLifetime(response, shared)
    age = current_age

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, shared, reason)

    if response.no_store or (request is not None and request.no_store):
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if shared and not authorized and not response.public:
        return result(BYPASS, "unauthorized request for non-public response")
    if response.no_cache or (request is not None and request.no_cache):
        return result(REVALIDATE, "no-cache")
    if age < lifetime:
        return result(STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate or 0
    if swr > 0 and age - lifetime < swr:
        return result(SERVE_STALE, "stale-while-revalidate window")
    return result(REVALIDATE, "stale")


parse_cache_control = parseCacheControl
decide_cache_action = decideCacheAction
