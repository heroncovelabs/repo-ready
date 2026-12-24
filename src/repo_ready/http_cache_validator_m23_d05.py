"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns one or more ``Cache-Control`` field values into
a :class:`CacheControl`.  Directive names are case-insensitive, the first
occurrence of a repeated directive wins, and quoted arguments are unquoted.
Malformed delta-seconds arguments (negative, non-integer or missing) never
raise: the directive is treated as absent and recorded in ``invalid`` and
``errors``.

``freshness_lifetime`` (RFC 9111 section 4.2.1) and ``current_age``
(section 4.2.3) feed ``decide_cache_action``, which picks one action:

- ``bypass``: the response must not be stored or served from the cache
  (``no-store`` on either side, or ``private`` in a shared cache);
- ``revalidate``: the cache must check with the origin before serving
  (``no-cache``, a stale response, or a request ``max-age`` that is exceeded);
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``store_fresh``: the response is fresh and may be served as is.

Qualified ``private`` and ``no-cache`` forms are treated like the unqualified
forms, which is the conservative reading.  Only the Python standard library is
used, so identical inputs always yield identical decisions.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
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

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are capped at 2**31.
_MAX_DELTA_SECONDS = 2**31
_DELTA_SECONDS = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES: frozenset[str] = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES: frozenset[str] = frozenset(
    {"no-cache", "no-store", "immutable", "private", "public", "must-revalidate", "proxy-revalidate"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds directives are ``None`` when absent or malformed; the names
    of malformed directives are listed in ``invalid`` and described in
    ``errors``.  Unknown directives are ignored.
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
    invalid: frozenset[str] = frozenset()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str

    @property
    def fresh(self) -> bool:
        return self.current_age < self.freshness_lifetime


def _split_directives(value: str) -> list[str]:
    """Split a field value on commas that are outside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = escaped = False
    for char in value:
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
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None or not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` field value; return ``None`` if absent or malformed."""
    if value is None:
        return None
    return _parse_delta_seconds(value.strip())


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse ``Cache-Control`` field values (one string or several field lines)."""
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    else:
        lines = list(header)
        if not all(isinstance(line, str) for line in lines):
            raise TypeError("header lines must be strings")

    deltas: dict[str, int] = {}
    flags: set[str] = set()
    seen: set[str] = set()
    invalid: set[str] = set()
    errors: list[str] = []
    for line in lines:
        for part in _split_directives(line):
            name, sep, raw = part.partition("=")
            name = name.strip().lower()
            if not name or name in seen:
                continue
            seen.add(name)
            if name in _DELTA_DIRECTIVES:
                argument = _unquote(raw.strip()) if sep else None
                seconds = _parse_delta_seconds(argument)
                if seconds is None:
                    invalid.add(name)
                    errors.append(f"{name}: expected a non-negative integer, got {argument!r}")
                else:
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
        invalid=frozenset(invalid),
        errors=tuple(errors),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool, expires_delta: int | None = None) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; both fall back to
    ``expires_delta`` (``Expires`` minus ``Date``), then to zero.  A malformed
    directive that would have applied makes the response stale (lifetime 0).
    """
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires_delta is not None:
        return max(0, expires_delta)
    return 0


def current_age(
    *,
    now: float,
    request_time: float,
    response_time: float,
    date: float | None = None,
    age: int | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch; ``date`` is the ``Date`` field and
    ``age`` the parsed ``Age`` field of the stored response, if present.
    """
    for label, value in (("now", now), ("request_time", request_time), ("response_time", response_time)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{label} must be a finite number")
    if not request_time <= response_time <= now:
        raise ValueError("expected request_time <= response_time <= now")
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = response_time - request_time
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    request: CacheControl | None = None,
    expires_delta: int | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored ``response`` of ``age`` seconds.

    Rules apply in order: ``no-store`` (request or response) and ``private``
    in a shared cache bypass; ``no-cache`` revalidates; a fresh response is
    served unless the request ``max-age`` is exceeded (ignored for
    ``immutable`` responses, as a plain reload does not override them); a
    stale response is served within ``stale-while-revalidate`` unless
    ``must-revalidate`` (or, in a shared cache, ``proxy-revalidate`` or
    ``s-maxage``) forbids it, and revalidated otherwise.
    """
    if isinstance(age, bool) or not isinstance(age, int) or age < 0:
        raise ValueError("age must be a non-negative integer")
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, expires_delta=expires_delta)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return decision(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache or request.no_cache:
        return decision(REVALIDATE, "no-cache requires revalidation")
    if age < lifetime:
        if request.max_age is not None and age > request.max_age and not response.immutable:
            return decision(REVALIDATE, f"age {age}s exceeds request max-age {request.max_age}s")
        return decision(STORE_FRESH, f"fresh for another {lifetime - age}s")

    stale_forbidden = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    window = response.stale_while_revalidate
    if window is not None and not stale_forbidden and age < lifetime + window:
        return decision(SERVE_STALE, f"stale by {age - lifetime}s, within stale-while-revalidate {window}s")
    return decision(REVALIDATE, f"stale by {age - lifetime}s")
