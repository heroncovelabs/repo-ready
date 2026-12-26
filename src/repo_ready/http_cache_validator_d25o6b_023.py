"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parseCacheControl` turns a ``Cache-Control``
header value into an immutable :class:`CacheControl` record.  Directive names
are matched case-insensitively.  Delta-seconds arguments (``max-age``,
``s-maxage``, ``stale-while-revalidate``, ``stale-if-error``, ``min-fresh``)
must be plain non-negative decimal integers; malformed arguments are ignored
and their names are listed in ``malformed`` instead of raising.

:func:`freshnessLifetime` and :func:`currentAge` implement the RFC 9111
sections 4.2 and 4.2.3 arithmetic on integer seconds.
:func:`decideCacheAction` picks one of the actions in :data:`ACTIONS` for a
request/response pair as seen by a shared or a private cache.

Actions
-------
- ``store_fresh``: the response is fresh; store it and serve it.
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` allowance; serve it and revalidate in background.
- ``revalidate``: the stored response must be revalidated with the origin
  before use.
- ``bypass``: the response must not be stored or served from the cache; the
  request goes to the origin.

Every ``decideCacheAction`` result carries a ``reason`` string naming the rule
that applied, so decisions can be audited.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "CacheControl",
    "CacheDecision",
    "currentAge",
    "decideCacheAction",
    "freshnessLifetime",
    "parseAgeHeader",
    "parseCacheControl",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
]

#: Cache actions, as returned in :attr:`CacheDecision.action`.
STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, SERVE_STALE, REVALIDATE, BYPASS)

#: Largest delta-seconds value accepted; larger values are clamped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_RE = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "min-fresh", "stale-while-revalidate", "stale-if-error"})
_FLAG_DIRECTIVES = frozenset(
    {"no-store", "no-transform", "only-if-cached", "must-revalidate", "proxy-revalidate", "must-understand", "public", "immutable"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; absent directives are ``None``/``False``/``()``."""

    max_age: int | None = None
    s_maxage: int | None = None
    min_fresh: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    must_understand: bool = False
    public: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    immutable: bool = False
    unknown: tuple[str, ...] = ()
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decideCacheAction`: one of :data:`ACTIONS` plus the rule that chose it."""

    action: str
    reason: str


def _split_directives(value: str) -> list[str]:
    """Split on commas that are outside quoted strings; drop empty items."""
    items: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in value:
        if in_quotes:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_quotes = False
        elif char == ",":
            items.append("".join(current))
            current = []
        else:
            current.append(char)
            if char == '"':
                in_quotes = True
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def _unquote(arg: str) -> str:
    if len(arg) >= 2 and arg[0] == arg[-1] == '"':
        return re.sub(r"\\(.)", r"\1", arg[1:-1])
    return arg


def _field_names(arg: str) -> tuple[str, ...]:
    return tuple(name.strip().lower() for name in arg.split(",") if name.strip())


def parseAgeHeader(value: str | None) -> int | None:
    """Return the ``Age`` header value as non-negative seconds, or ``None`` if malformed or absent.

    Only plain decimal digits are accepted, so ``"-1"``, ``"1.5"`` and ``"abc"``
    yield ``None``.  Values above :data:`MAX_DELTA_SECONDS` are clamped.
    """
    if value is None:
        return None
    text = value.strip()
    if not _DELTA_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parseCacheControl(value: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or empty means no directives.

    Malformed delta-seconds (negative, fractional, non-numeric or empty) are
    skipped and their directive name is recorded in ``malformed``.  Unrecognised
    directive names are recorded in ``unknown``.  Parsing never raises for
    string input; a non-string value raises :class:`TypeError`.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError(f"Cache-Control must be a string or None, got {type(value).__name__}")
    fields: dict[str, object] = {}
    unknown: list[str] = []
    malformed: list[str] = []
    for item in _split_directives(value):
        name, _, raw_arg = item.partition("=")
        name = name.strip().lower()
        has_arg = "=" in item
        arg = _unquote(raw_arg.strip()) if has_arg else ""
        if name in _DELTA_DIRECTIVES:
            text = arg.strip()
            if not has_arg or not _DELTA_RE.fullmatch(text):
                malformed.append(name)
                continue
            fields[name.replace("-", "_")] = min(int(text), MAX_DELTA_SECONDS)
        elif name == "no-cache":
            if has_arg:
                fields["no_cache_fields"] = _field_names(arg)
            else:
                fields["no_cache"] = True
        elif name == "private":
            if has_arg:
                fields["private_fields"] = _field_names(arg)
            else:
                fields["private"] = True
        elif name in _FLAG_DIRECTIVES:
            fields[name.replace("-", "_")] = True
        elif name:
            unknown.append(name)
    return CacheControl(
        **fields,  # type: ignore[arg-type]
        unknown=tuple(unknown),
        malformed=tuple(malformed),
    )


def _check_int(name: str, value: object, *, minimum: int | None = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def freshnessLifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires_lifetime: int | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache uses ``s-maxage`` in preference to ``max-age``; a private
    cache ignores ``s-maxage``.  ``expires_lifetime`` is the lifetime derived
    from an ``Expires`` header (``Expires`` minus ``Date``), used only when no
    ``max-age`` applies.  Heuristic freshness is not modelled: when no source
    applies the lifetime is ``0``.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if not isinstance(shared, bool):
        raise TypeError(f"shared must be a bool, got {type(shared).__name__}")
    if expires_lifetime is not None:
        _check_int("expires_lifetime", expires_lifetime)
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires_lifetime is not None:
        return expires_lifetime
    return 0


def currentAge(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_value: int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``request_time`` and ``response_time`` are when the request was sent and
    the response received; ``now`` is the current time; ``date_value`` is the
    ``Date`` header and ``age_value`` the parsed ``Age`` header (``None`` when
    absent).  Times are integer seconds and must satisfy
    ``request_time <= response_time <= now``.
    """
    _check_int("request_time", request_time, minimum=None)
    _check_int("response_time", response_time, minimum=None)
    _check_int("now", now, minimum=None)
    if date_value is not None:
        _check_int("date_value", date_value, minimum=None)
    if age_value is not None:
        _check_int("age_value", age_value)
    if not request_time <= response_time <= now:
        raise ValueError("times must satisfy request_time <= response_time <= now")
    apparent_age = max(0, response_time - date_value) if date_value is not None else 0
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decideCacheAction(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    freshness: int,
    age: int,
    has_validator: bool = False,
) -> CacheDecision:
    """Decide what a cache does with a stored or incoming response.

    Rules, in order:

    1. ``no-store`` on the request or the response: ``bypass``.
    2. ``private`` response in a shared cache: ``bypass``.
    3. ``no-cache`` on the request or the response: ``revalidate``.
    4. The response is fresh when ``age < freshness``, the request's
       ``max-age`` is not exceeded by ``age``, and the remaining freshness
       ``freshness - age`` is at least the request's ``min-fresh``:
       ``store_fresh``.
    5. Stale, and ``stale-while-revalidate`` allows it (the staleness
       ``age - freshness`` is no more than the window) and the response has
       no ``must-revalidate``: ``serve_stale``.
    6. Stale otherwise: ``revalidate`` when a validator is available, else
       ``bypass``.
    """
    if not isinstance(request, CacheControl) or not isinstance(response, CacheControl):
        raise TypeError("request and response must be CacheControl records")
    if not isinstance(shared, bool) or not isinstance(has_validator, bool):
        raise TypeError("shared and has_validator must be bools")
    _check_int("freshness", freshness)
    _check_int("age", age)
    if request.no_store or response.no_store:
        return CacheDecision(BYPASS, "no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, "private response in shared cache")
    if request.no_cache or response.no_cache:
        return CacheDecision(REVALIDATE, "no-cache")
    remaining = freshness - age
    if request.max_age is not None and age > request.max_age:
        return CacheDecision(REVALIDATE, "request max-age exceeded")
    if remaining > 0 and (request.min_fresh is None or remaining >= request.min_fresh):
        return CacheDecision(STORE_FRESH, "fresh")
    window = response.stale_while_revalidate
    if window is not None and not response.must_revalidate and -remaining <= window:
        return CacheDecision(SERVE_STALE, "stale-while-revalidate")
    if has_validator:
        return CacheDecision(REVALIDATE, "stale")
    return CacheDecision(BYPASS, "stale without validator")


parse_age_header = parseAgeHeader
parse_cache_control = parseCacheControl
decide_cache_action = decideCacheAction
current_age = currentAge
freshness_lifetime = freshnessLifetime
