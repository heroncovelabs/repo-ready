"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

Pure standard library.  :func:`parseCacheControl` turns a ``Cache-Control``
header value (request or response) into a :class:`CacheControl` record.
Directive names are matched case-insensitively.  Delta-seconds directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be a run of ASCII
digits; a negative, fractional, quoted or otherwise malformed value is recorded
in :attr:`CacheControl.invalid` and ignored, so it never raises.

:func:`freshness_lifetime` computes the lifetime of a stored response for a
shared or a private cache, :func:`parseAge` reads an ``Age`` header safely and
:func:`current_age` applies the corrected-age arithmetic of RFC 9111 section
4.2.3.  :func:`decide` returns a :class:`CacheDecision` whose ``action`` is one
of :data:`ACTIONS`:

- ``bypass``: the cache must neither store nor reuse the response (``no-store``
  on either side, or a ``private`` response seen by a shared cache);
- ``store_fresh``: the response is fresh and may be stored and served;
- ``serve_stale``: the response is stale, but within its
  ``stale-while-revalidate`` window and not ``must-revalidate``;
- ``revalidate``: the response must be validated with the origin first.

Times are whole seconds.  Negative ages or lifetimes raise :class:`ValueError`.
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
    "decide",
    "freshness_lifetime",
    "parseAge",
    "parseCacheControl",
    "parse_age",
    "parse_cache_control",
]

BYPASS = "bypass"
STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
#: Decision actions, in order of preference.
ACTIONS: tuple[str, ...] = (STORE_FRESH, SERVE_STALE, REVALIDATE, BYPASS)

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FIELD_DIRECTIVES = ("no-cache", "private")
_FLAG_DIRECTIVES = (
    "no-store",
    "public",
    "must-revalidate",
    "proxy-revalidate",
    "immutable",
    "no-transform",
    "only-if-cached",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``no_cache`` and ``private`` are ``True`` only for the bare directive; the
    field-qualified forms are kept in ``no_cache_fields`` / ``private_fields``.
    ``invalid`` lists the malformed directives that were ignored.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`: the ``action`` and a short ``reason``."""

    action: str
    reason: str
    current_age: int
    freshness_lifetime: int


def _split_directives(value: str) -> list[str]:
    """Split on commas that are outside quoted strings; drop empty pieces."""
    pieces: list[str] = []
    current: list[str] = []
    in_quote = False
    escaped = False
    for char in value:
        if escaped:
            current.append(char)
            escaped = False
        elif in_quote and char == "\\":
            current.append(char)
            escaped = True
        elif char == '"':
            current.append(char)
            in_quote = not in_quote
        elif char == "," and not in_quote:
            pieces.append("".join(current))
            current = []
        else:
            current.append(char)
    pieces.append("".join(current))
    return [piece.strip() for piece in pieces if piece.strip()]


def _field_list(raw: str) -> tuple[str, ...]:
    """Return the unquoted, lower-cased field names of a quoted list."""
    body = raw[1:-1]
    names = [part.strip().lower() for part in body.split(",")]
    return tuple(name for name in names if name)


def parseCacheControl(value: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or blank gives no directives.

    Malformed directives are ignored and listed in ``invalid``.  Unknown
    directives are ignored as RFC 9111 requires.  The first occurrence of a
    directive wins.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError(f"Cache-Control must be a string or None, got {type(value).__name__}")
    fields: dict[str, object] = {}
    invalid: list[str] = []
    for piece in _split_directives(value):
        name, has_arg, raw_arg = piece.partition("=")
        name = name.strip().lower()
        raw_arg = raw_arg.strip()
        if name in fields:
            continue
        if name in _DELTA_DIRECTIVES:
            if has_arg and _DELTA_SECONDS_RE.fullmatch(raw_arg):
                fields[name] = int(raw_arg)
            else:
                invalid.append(piece)
        elif name in _FIELD_DIRECTIVES:
            if not has_arg:
                fields[name] = True
            elif raw_arg.startswith('"') and raw_arg.endswith('"') and len(raw_arg) >= 2:
                fields[name + "_fields"] = _field_list(raw_arg)
            else:
                invalid.append(piece)
        elif name in _FLAG_DIRECTIVES:
            if has_arg:
                invalid.append(piece)
            else:
                fields[name] = True
        elif name:
            continue
        else:
            invalid.append(piece)
    return CacheControl(
        max_age=fields.get("max-age"),
        s_maxage=fields.get("s-maxage"),
        stale_while_revalidate=fields.get("stale-while-revalidate"),
        no_cache=bool(fields.get("no-cache", False)),
        no_cache_fields=fields.get("no-cache_fields", ()),
        no_store=bool(fields.get("no-store", False)),
        private=bool(fields.get("private", False)),
        private_fields=fields.get("private_fields", ()),
        public=bool(fields.get("public", False)),
        must_revalidate=bool(fields.get("must-revalidate", False)),
        proxy_revalidate=bool(fields.get("proxy-revalidate", False)),
        immutable=bool(fields.get("immutable", False)),
        no_transform=bool(fields.get("no-transform", False)),
        only_if_cached=bool(fields.get("only-if-cached", False)),
        invalid=tuple(invalid),
    )


parse_cache_control = parseCacheControl


def _check_seconds(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


def parseAge(value: str | None) -> int | None:
    """Parse an ``Age`` header value into whole seconds.

    Returns ``None`` when the header is absent or malformed (negative, signed,
    fractional, blank or non-numeric).  Never raises for header text.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _DELTA_SECONDS_RE.fullmatch(text):
        return None
    return int(text)


parse_age = parseAge


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds of a response.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Without either directive the lifetime is ``0``
    (heuristic freshness is not modelled here).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date_value: int,
    request_time: int,
    response_time: int,
    age_value: int,
    now: int,
) -> int:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    All arguments are whole seconds on one clock.  ``request_time`` must not be
    after ``response_time``, which must not be after ``now``.
    """
    date_value = _check_seconds("date_value", date_value)
    request_time = _check_seconds("request_time", request_time)
    response_time = _check_seconds("response_time", response_time)
    age_value = _check_seconds("age_value", age_value)
    now = _check_seconds("now", now)
    if request_time > response_time:
        raise ValueError("request_time must not be after response_time")
    if response_time > now:
        raise ValueError("response_time must not be after now")
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
) -> CacheDecision:
    """Decide how a cache treats a stored or incoming response.

    ``age`` is the response's current age in seconds.  ``shared`` selects
    shared-cache rules.  Checks run in this order: ``no-store`` (bypass), a
    private response in a shared cache (bypass), request or response
    ``no-cache`` (revalidate), freshness (store_fresh), then the
    ``stale-while-revalidate`` window (serve_stale) unless the response is
    ``must-revalidate`` (or ``proxy-revalidate`` for shared caches), else
    revalidate.
    """
    if not isinstance(request, CacheControl) or not isinstance(response, CacheControl):
        raise TypeError("request and response must be CacheControl records")
    if not isinstance(shared, bool):
        raise TypeError(f"shared must be a bool, got {type(shared).__name__}")
    age = _check_seconds("age", age)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, age, lifetime)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and (response.private or response.private_fields):
        return result(BYPASS, "private response in shared cache")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if response.no_cache or response.no_cache_fields:
        return result(REVALIDATE, "response no-cache")
    if age < lifetime:
        return result(STORE_FRESH, "fresh")
    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    window = response.stale_while_revalidate or 0
    if not must_revalidate and age - lifetime <= window and window > 0:
        return result(SERVE_STALE, "stale within stale-while-revalidate")
    return result(REVALIDATE, "stale")
