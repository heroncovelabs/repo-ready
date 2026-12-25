"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns a ``Cache-Control``
header value into an immutable :class:`CacheControl`; directive names are
matched case-insensitively.  Delta-seconds directives (``max-age``,
``s-maxage``, ``stale-while-revalidate``, ...) must be non-negative integers;
a malformed or negative value is dropped and its name is recorded in
:attr:`CacheControl.invalid` instead of raising.  Unknown directives are
ignored, as RFC 9111 section 5.2.3 requires.

:func:`current_age` implements the age calculation of RFC 9111 section 4.2.3
from numeric timestamps (seconds), and :func:`decide` returns one of
:data:`ACTIONS` for a request/response pair:

- ``bypass``: the response must not be stored or served from the cache;
- ``store_fresh``: the stored response is fresh and may be served;
- ``serve_stale``: the response is stale but within ``stale-while-revalidate``;
- ``revalidate``: the cache must revalidate with the origin before use.

Precedence: ``no-store`` (request or response) wins over everything, then a
private response in a shared cache, then ``no-cache``; freshness is decided
last.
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
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, SERVE_STALE, REVALIDATE, BYPASS)

_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "max-stale", "min-fresh", "stale-while-revalidate", "stale-if-error"}
)
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "no-transform", "only-if-cached", "must-revalidate",
     "proxy-revalidate", "immutable", "private", "public"}
)
_DELTA_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds fields are ``None`` when absent or malformed.  ``no_cache``
    and ``private`` are ``True`` both for the bare directive and for the
    field-qualified form (the field list is not kept).  ``invalid`` lists the
    names of directives whose argument was malformed, in header order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    stale_while_revalidate: int | None = None
    stale_if_error: int | None = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    only_if_cached: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`; ``freshness_lifetime`` and ``current_age`` are seconds."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def _split_directives(value: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    for char in value:
        if char == '"':
            in_quotes = not in_quotes
        if char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return parts


def _unquote(arg: str) -> str:
    if len(arg) >= 2 and arg[0] == '"' and arg[-1] == '"':
        return arg[1:-1]
    return arg


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` when absent, negative or non-integer."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Age must be a string or None, got {type(value).__name__}")
    text = value.strip()
    if not _DELTA_RE.fullmatch(text):
        return None
    return int(text)


def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or empty gives no directives."""
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError(f"Cache-Control must be a string or None, got {type(value).__name__}")
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for element in _split_directives(value):
        name, has_arg, arg = element.partition("=")
        name = name.strip().lower()
        arg = arg.strip()
        if not name:
            continue
        if name in _DELTA_DIRECTIVES:
            if has_arg and _DELTA_RE.fullmatch(_unquote(arg)):
                number = int(_unquote(arg))
                if name in deltas and deltas[name] != number:
                    invalid.append(name)
                    deltas.pop(name)
                elif name not in deltas and name not in invalid:
                    deltas[name] = number
            else:
                invalid.append(name)
                deltas.pop(name, None)
        elif name in _FLAG_DIRECTIVES:
            if has_arg and name not in ("no-cache", "private"):
                invalid.append(name)
            else:
                flags.add(name)
        # Unknown directives are ignored (RFC 9111 section 5.2.3).
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        max_stale=deltas.get("max-stale"),
        min_fresh=deltas.get("min-fresh"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        stale_if_error=deltas.get("stale-if-error"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        no_transform="no-transform" in flags,
        only_if_cached="only-if-cached" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for ``response``.

    A shared cache uses ``s-maxage`` when present, otherwise ``max-age``.  A
    private cache ignores ``s-maxage``.  With neither directive the lifetime
    is ``0``; heuristic freshness is not modelled.
    """
    if not isinstance(response, CacheControl):
        raise TypeError(f"response must be a CacheControl, got {type(response).__name__}")
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def _check_time(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    return float(value)


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``date`` is the origin ``Date`` header as epoch seconds; ``request_time``
    and ``response_time`` are when the request was sent and the response was
    received; ``now`` is the current time.  ``age_value`` is the parsed ``Age``
    header, or ``None``.  Requires ``request_time <= response_time <= now``.
    """
    date = _check_time("date", date)
    request_time = _check_time("request_time", request_time)
    response_time = _check_time("response_time", response_time)
    now = _check_time("now", now)
    if request_time > response_time:
        raise ValueError("request_time must not be after response_time")
    if response_time > now:
        raise ValueError("response_time must not be after now")
    if age_value is not None:
        if isinstance(age_value, bool) or not isinstance(age_value, int):
            raise TypeError("age_value must be an int or None")
        if age_value < 0:
            raise ValueError("age_value must not be negative")
    apparent_age = max(0.0, response_time - date)
    corrected_age_value = (age_value or 0) + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: float,
    shared: bool,
) -> CacheDecision:
    """Return the cache action for a request/response pair.

    ``age`` is the current age in seconds (see :func:`current_age`).  Set
    ``shared`` to ``True`` for a shared cache, ``False`` for a private one.
    Precedence: ``no-store`` in either header gives ``bypass``; a private
    response in a shared cache gives ``bypass``; ``no-cache`` in either header
    gives ``revalidate``; then freshness decides between ``store_fresh``,
    ``serve_stale`` (within ``stale-while-revalidate``) and ``revalidate``.
    """
    if not isinstance(request, CacheControl) or not isinstance(response, CacheControl):
        raise TypeError("request and response must be CacheControl instances")
    age = _check_time("age", age)
    if age < 0:
        raise ValueError("age must not be negative")
    lifetime = freshness_lifetime(response, shared=shared)
    if request.no_store or response.no_store:
        return CacheDecision(BYPASS, "no-store", lifetime, age)
    if shared and response.private:
        return CacheDecision(BYPASS, "private response in shared cache", lifetime, age)
    if response.no_cache:
        return CacheDecision(REVALIDATE, "response no-cache", lifetime, age)
    if request.no_cache:
        return CacheDecision(REVALIDATE, "request no-cache", lifetime, age)
    if age < lifetime:
        return CacheDecision(STORE_FRESH, "fresh", lifetime, age)
    staleness = age - lifetime
    if response.must_revalidate or (shared and response.proxy_revalidate):
        return CacheDecision(REVALIDATE, "stale and must-revalidate", lifetime, age)
    swr = response.stale_while_revalidate
    if swr is not None and swr > 0 and staleness <= swr:
        return CacheDecision(SERVE_STALE, "stale within stale-while-revalidate", lifetime, age)
    return CacheDecision(REVALIDATE, "stale", lifetime, age)
