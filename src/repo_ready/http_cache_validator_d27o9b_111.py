"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

The module is pure and deterministic: it never reads the clock, so callers
pass every timestamp in explicitly (seconds since the epoch, as floats).

Main entry points:

``parse_cache_control``
    Parse a request or response ``Cache-Control`` header value into a
    :class:`CacheControl`.  Directive names are case-insensitive.  Malformed
    delta-second values (missing, negative, non-digit, possibly quoted) never
    raise; they are recorded in :attr:`CacheControl.malformed`.

``parse_delta_seconds``
    Strict parser for delta-seconds values (used for ``Age`` as well).
    Values above ``2**31`` are clamped to ``2**31`` (RFC 9111, 1.2.2).

``freshness_lifetime``
    Freshness lifetime of a response for a shared or private cache.

``current_age``
    Current age of a stored response (RFC 9111, 4.2.3).

``decide_action``
    Deterministic cache action: ``store_fresh``, ``revalidate``,
    ``serve_stale`` or ``bypass``.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "MAX_DELTA_SECONDS",
    "current_age",
    "decide_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_BOOLEAN_DIRECTIVES = (
    "no-store",
    "immutable",
    "must-revalidate",
    "public",
)
_WHITESPACE = " \t"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``malformed`` holds the lowercase names of delta-second directives whose
    value was missing, negative, non-integer, or conflicting with a duplicate.
    A malformed directive is represented as ``None`` in its numeric field.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    malformed: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_action` with the values it was based on."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


class _Malformed:
    """Sentinel for a delta-second value that failed validation."""

    __slots__ = ()


_MALFORMED = _Malformed()


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Parse a delta-seconds value, returning ``None`` when it is invalid.

    The value must consist only of the ASCII digits ``0``-``9``; it may be
    wrapped in double quotes.  Anything else (empty, negative, signed,
    fractional, embedded whitespace, ``None``) yields ``None``.  Values above
    ``2**31`` are clamped to ``2**31``.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("delta-seconds value must be a str or None")
    text = value.strip(_WHITESPACE)
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not text or not all("0" <= ch <= "9" for ch in text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[tuple[str, Optional[str]]]:
    """Split a header into ``(name, raw_value)`` pairs.

    Commas inside double-quoted strings do not separate directives, and a
    backslash inside quotes escapes the next character.  Empty elements are
    skipped.
    """
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
        if in_quotes:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
        elif ch == '"':
            in_quotes = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))

    result: list[tuple[str, Optional[str]]] = []
    for part in parts:
        element = part.strip(_WHITESPACE)
        if not element:
            continue
        name, sep, raw = element.partition("=")
        name = name.strip(_WHITESPACE).lower()
        if not name:
            continue
        if not sep:
            result.append((name, None))
            continue
        raw = raw.strip(_WHITESPACE)
        if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
            result.append((name, _unquote(raw[1:-1])))
        else:
            result.append((name, raw))
    return result


def _unquote(body: str) -> str:
    out: list[str] = []
    escaped = False
    for ch in body:
        if escaped:
            out.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        else:
            out.append(ch)
    return "".join(out)


def _split_field_list(value: str) -> tuple[str, ...]:
    return tuple(
        item.strip(_WHITESPACE).lower()
        for item in value.split(",")
        if item.strip(_WHITESPACE)
    )


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value (request or response).

    ``None`` or an empty string yields an all-default :class:`CacheControl`.
    Unknown directives are ignored.  Repeated delta-second directives must
    agree; conflicting repeats are treated as malformed.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("Cache-Control header must be a str or None")

    delta_values: dict[str, list[object]] = {name: [] for name in _DELTA_DIRECTIVES}
    flags = {name: False for name in ("no-cache", "private") + _BOOLEAN_DIRECTIVES}
    fields: list[str] = []
    malformed: set[str] = set()

    for name, raw in _split_directives(header):
        if name in delta_values:
            parsed = parse_delta_seconds(raw) if raw is not None else None
            if parsed is None:
                delta_values[name].append(_MALFORMED)
            else:
                delta_values[name].append(parsed)
        elif name in ("no-cache", "private"):
            flags[name] = True
            if raw is not None:
                fields.extend(_split_field_list(raw))
        elif name in _BOOLEAN_DIRECTIVES:
            flags[name] = True
            if raw is not None:
                malformed.add(name)

    resolved: dict[str, Optional[int]] = {}
    for name, values in delta_values.items():
        if not values:
            resolved[name] = None
            continue
        if any(v is _MALFORMED for v in values) or len(set(values)) > 1:
            malformed.add(name)
            resolved[name] = None
        else:
            resolved[name] = values[0]  # type: ignore[assignment]

    return CacheControl(
        max_age=resolved["max-age"],
        s_maxage=resolved["s-maxage"],
        stale_while_revalidate=resolved["stale-while-revalidate"],
        no_cache=flags["no-cache"],
        no_cache_fields=tuple(dict.fromkeys(fields)),
        no_store=flags["no-store"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        must_revalidate=flags["must-revalidate"],
        malformed=frozenset(malformed),
    )


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the explicit freshness lifetime in whole seconds.

    For a shared cache a valid ``s-maxage`` overrides ``max-age``.  A malformed
    ``s-maxage`` does not fall back to ``max-age``: the lifetime is 0.  A
    private cache ignores ``s-maxage`` entirely.  A malformed ``max-age``
    gives 0.  With no explicit directive the lifetime is 0 (heuristic
    freshness is not computed here).
    """
    if shared:
        if "s-maxage" in cc.malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed:
        return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    age_value: Optional[int] = None,
    date_value: Optional[float] = None,
) -> float:
    """Return the current age of a stored response (RFC 9111, 4.2.3).

    ``age_value`` is the parsed ``Age`` header (``None`` when absent or
    invalid); ``date_value`` is the ``Date`` header as epoch seconds.
    """
    apparent_age = max(0.0, response_time - date_value) if date_value is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_action(
    response: CacheControl,
    request: CacheControl,
    *,
    shared: bool,
    age: float,
    lifetime: Optional[int] = None,
) -> CacheDecision:
    """Decide what a cache does with a stored or incoming response.

    Precedence, first match wins:

    1. ``no-store`` on the request or response, or a ``private`` response in a
       shared cache: ``bypass``.
    2. ``no-cache`` on the request or response: ``revalidate``.
    3. Request ``max-age`` that is malformed or below the current age:
       ``revalidate``.
    4. Current age below freshness lifetime: ``store_fresh``.
    5. Stale and ``must-revalidate`` present: ``revalidate``.
    6. Stale within a valid ``stale-while-revalidate`` window: ``serve_stale``.
    7. Otherwise ``revalidate``.

    ``lifetime`` overrides the freshness lifetime derived from ``response``.
    """
    if lifetime is None:
        lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store:
        return result(ACTION_BYPASS, "request no-store")
    if response.no_store:
        return result(ACTION_BYPASS, "response no-store")
    if shared and response.private:
        return result(ACTION_BYPASS, "private response in shared cache")
    if request.no_cache:
        return result(ACTION_REVALIDATE, "request no-cache")
    if response.no_cache:
        return result(ACTION_REVALIDATE, "response no-cache")
    if "max-age" in request.malformed:
        return result(ACTION_REVALIDATE, "malformed request max-age")
    if request.max_age is not None and age > request.max_age:
        return result(ACTION_REVALIDATE, "request max-age exceeded")
    if age < lifetime:
        return result(ACTION_STORE_FRESH, "fresh")
    if response.must_revalidate:
        return result(ACTION_REVALIDATE, "stale and must-revalidate")
    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return result(ACTION_SERVE_STALE, "stale within stale-while-revalidate")
    return result(ACTION_REVALIDATE, "stale")
