"""Parse HTTP ``Cache-Control`` directives and decide cache actions (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a header value into a
frozen :class:`CacheControl` record; directive names are matched
case-insensitively.  :func:`parse_age` validates an ``Age`` header.
:func:`current_age` computes the current age of a stored response following
RFC 9111 section 4.2.3, and :func:`decide_cache_action` returns a
:class:`CacheDecision` whose ``action`` is one of :data:`ACTIONS`:

- ``store_fresh``: the response is fresh and may be stored and served as is;
- ``serve_stale``: the response is stale but may be served while it is
  revalidated in the background (``stale-while-revalidate``);
- ``revalidate``: the response must be validated with the origin before use;
- ``bypass``: the response must not be stored or served from the cache.

Malformed delta-seconds values (negative, non-integer, empty, quoted, or
conflicting duplicates) never raise.  They are ignored and their directive
names are listed in ``CacheControl.invalid``.
"""

from __future__ import annotations

import math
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
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

#: Cache actions, in documentation order.
STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, SERVE_STALE, REVALIDATE, BYPASS)

_DELTA_NAMES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_NAMES = ("no-store", "must-revalidate", "proxy-revalidate", "immutable", "private", "public", "no-cache")
_DELTA_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds fields are ``None`` when absent or malformed.  ``no_cache``
    and ``private`` are ``True`` only for the unqualified forms; the
    field-qualified forms are kept in ``no_cache_fields`` and
    ``private_fields``.  ``invalid`` lists directives that were malformed.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def _split_tokens(header: str) -> list[str]:
    """Split on commas outside quoted strings; empty elements are dropped."""
    tokens: list[str] = []
    buffer: list[str] = []
    quoted = False
    for char in header:
        if char == '"':
            quoted = not quoted
        if char == "," and not quoted:
            tokens.append("".join(buffer))
            buffer = []
        else:
            buffer.append(char)
    tokens.append("".join(buffer))
    return [token.strip() for token in tokens if token.strip()]


def _field_list(value: str) -> tuple[str, ...] | None:
    """Return the field names of a quoted-string argument, or ``None`` if malformed."""
    if len(value) < 2 or not (value.startswith('"') and value.endswith('"')):
        return None
    fields = tuple(item.strip().lower() for item in value[1:-1].split(",") if item.strip())
    return fields or None


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or ``""`` gives no directives."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError(f"Cache-Control must be a string or None, got {type(header).__name__}")
    deltas: dict[str, int] = {}
    conflicted: set[str] = set()
    invalid: list[str] = []
    flags: set[str] = set()
    fields: dict[str, tuple[str, ...]] = {}
    for token in _split_tokens(header):
        name, separator, value = token.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if name in _DELTA_NAMES:
            if name in conflicted:
                continue
            if not separator or not _DELTA_RE.fullmatch(value):
                invalid.append(name)
                continue
            number = int(value)
            if name in deltas and deltas[name] != number:
                invalid.append(name)
                conflicted.add(name)
                del deltas[name]
                continue
            deltas[name] = number
        elif name in ("no-cache", "private") and separator:
            parsed = _field_list(value)
            if parsed is None:
                invalid.append(name)
            else:
                fields[name] = parsed
        elif name in _FLAG_NAMES:
            if separator:
                invalid.append(name)
            else:
                flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_cache_fields=fields.get("no-cache", ()),
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        private_fields=fields.get("private", ()),
        public="public" in flags,
        invalid=tuple(dict.fromkeys(invalid)),
    )


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header; return ``None`` when absent or not a non-negative integer."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Age must be a string or None, got {type(value).__name__}")
    text = value.strip()
    if not _DELTA_RE.fullmatch(text):
        return None
    return int(text)


def freshness_lifetime(control: CacheControl, shared: bool = False) -> int:
    """Return the freshness lifetime in seconds.

    A shared cache uses ``s-maxage`` in preference to ``max-age``; a private
    cache ignores ``s-maxage``.  Without either directive the lifetime is 0,
    because heuristic freshness is not modelled here.
    """
    if not isinstance(control, CacheControl):
        raise TypeError(f"control must be a CacheControl, got {type(control).__name__}")
    if shared and control.s_maxage is not None:
        return control.s_maxage
    if control.max_age is not None:
        return control.max_age
    return 0


def _check_time(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def current_age(
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_value: int | None = None,
) -> float:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``request_time`` and ``response_time`` are when the request was sent and
    the response received; ``now`` is the current time; ``date`` is the
    origin ``Date`` as epoch seconds (``None`` means the response time is
    used); ``age_value`` is a validated ``Age`` header (see :func:`parse_age`).
    All times are in seconds.  Raises :class:`ValueError` for a negative
    ``age_value``, a response received before the request, or ``now`` before
    the response.
    """
    request_time = _check_time("request_time", request_time)
    response_time = _check_time("response_time", response_time)
    now = _check_time("now", now)
    if date is not None:
        date = _check_time("date", date)
    if age_value is not None:
        if isinstance(age_value, bool) or not isinstance(age_value, int):
            raise TypeError(f"age_value must be an int or None, got {type(age_value).__name__}")
        if age_value < 0:
            raise ValueError(f"age_value must not be negative, got {age_value}")
    if response_time < request_time:
        raise ValueError("response_time must not be before request_time")
    if now < response_time:
        raise ValueError("now must not be before response_time")
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide_cache_action(
    response: CacheControl,
    age: float,
    shared: bool = False,
    request: CacheControl | None = None,
) -> CacheDecision:
    """Decide what a cache does with a stored response of the given ``age``.

    ``shared`` selects shared-cache rules (``s-maxage``, and ``private``
    responses are bypassed).  ``request`` is the parsed request
    ``Cache-Control``; its ``no-store``, ``no-cache`` and ``max-age``
    directives apply too.  Precedence: ``no-store`` (either side) gives
    ``bypass``; then ``private`` for a shared cache gives ``bypass``; then
    ``no-cache`` gives ``revalidate``; then freshness is compared with the
    age.  A stale response may be served only when ``stale-while-revalidate``
    covers the staleness and neither ``must-revalidate`` nor (for a shared
    cache) ``proxy-revalidate`` is set.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if request is not None and not isinstance(request, CacheControl):
        raise TypeError(f"request must be a CacheControl or None, got {type(request).__name__}")
    if isinstance(age, bool) or not isinstance(age, (int, float)):
        raise TypeError(f"age must be a number, got {type(age).__name__}")
    if not math.isfinite(age) or age < 0:
        raise ValueError(f"age must be a finite non-negative number, got {age!r}")
    lifetime = freshness_lifetime(response, shared)
    age = float(age)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or (request is not None and request.no_store):
        return decision(BYPASS, "no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in shared cache")
    if response.no_cache and not response.no_cache_fields:
        return decision(REVALIDATE, "no-cache")
    if request is not None and request.no_cache:
        return decision(REVALIDATE, "request no-cache")
    if request is not None and request.max_age is not None and age > request.max_age:
        return decision(REVALIDATE, "request max-age exceeded")
    if age < lifetime:
        return decision(STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate or 0
    may_serve_stale = not (response.must_revalidate or (shared and response.proxy_revalidate))
    if may_serve_stale and swr > 0 and age < lifetime + swr:
        return decision(SERVE_STALE, "stale-while-revalidate window")
    return decision(REVALIDATE, "stale")
