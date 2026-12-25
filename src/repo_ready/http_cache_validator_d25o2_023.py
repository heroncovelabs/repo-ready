"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

``parse_cache_control`` turns a header value into an immutable
:class:`CacheControl`.  Directive names are case-insensitive, quoted-string
values are accepted, and malformed delta-seconds (negative, non-integer,
empty) are ignored and recorded in ``CacheControl.errors`` instead of raising.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1
and 4.2.3 in simplified form, and ``decide`` combines them into one of four
deterministic actions: ``store_fresh``, ``revalidate``, ``serve_stale`` or
``bypass``.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

__all__ = [
    "BYPASS",
    "CacheControl",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# Larger values are clamped, as RFC 9111 section 1.2.2 permits.
MAX_DELTA_SECONDS = 2**31

_DELTA_FIELDS = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
    "stale-if-error": "stale_if_error",
    "max-stale": "max_stale",
    "min-fresh": "min_fresh",
}
_FLAG_FIELDS = {
    name: name.replace("-", "_")
    for name in (
        "no-cache",
        "no-store",
        "no-transform",
        "immutable",
        "private",
        "public",
        "must-revalidate",
        "proxy-revalidate",
        "only-if-cached",
    )
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control header; unset delta values are ``None``."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    stale_if_error: Optional[int] = None
    max_stale: Optional[int] = None
    min_fresh: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    no_transform: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    only_if_cached: bool = False
    # ``max-stale`` without a value accepts any staleness.
    max_stale_any: bool = False
    extensions: tuple[tuple[str, Optional[str]], ...] = ()
    errors: tuple[str, ...] = ()


def _split_directives(header: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    quoted = False
    escaped = False
    for ch in header:
        if quoted:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        inner = value[1:-1]
        out: list[str] = []
        i = 0
        while i < len(inner):
            if inner[i] == "\\" and i + 1 < len(inner):
                i += 1
            out.append(inner[i])
            i += 1
        return "".join(out)
    return value


def _parse_delta(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    text = _unquote(value.strip())
    if not text or not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value; never raises on bad input."""
    if not isinstance(header, str):
        return CacheControl()
    values: dict[str, object] = {}
    extensions: list[tuple[str, Optional[str]]] = []
    errors: list[str] = []
    for part in _split_directives(header):
        name, sep, raw = part.partition("=")
        name = name.strip().lower()
        raw_value = raw.strip() if sep else None
        if not name or any(c.isspace() for c in name):
            errors.append(f"malformed directive: {part!r}")
        elif name in _DELTA_FIELDS:
            if raw_value is None and name == "max-stale":
                values["max_stale_any"] = True
                continue
            seconds = _parse_delta(raw_value)
            if seconds is None:
                errors.append(f"invalid delta-seconds for {name}: {raw_value!r}")
                continue
            # On duplicates the first valid occurrence wins.
            values.setdefault(_DELTA_FIELDS[name], seconds)
        elif name in _FLAG_FIELDS:
            values[_FLAG_FIELDS[name]] = True
        else:
            extensions.append((name, None if raw_value is None else _unquote(raw_value)))
    return CacheControl(**values, extensions=tuple(extensions), errors=tuple(errors))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool = False,
    expires_delta: Optional[int] = None,
    heuristic: Optional[int] = None,
) -> int:
    """Seconds the response stays fresh.

    Order: s-maxage (shared caches only), max-age, Expires minus Date
    (``expires_delta``), ``heuristic``, else 0.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires_delta is not None:
        return max(0, expires_delta)
    if heuristic is not None and heuristic > 0:
        return heuristic
    return 0


def current_age(
    *,
    age_header: Optional[str] = None,
    date: Optional[float] = None,
    request_time: Optional[float] = None,
    response_time: float = 0.0,
    now: float = 0.0,
) -> int:
    """RFC 9111 section 4.2.3 current_age; a malformed Age header counts as 0."""
    age_value = _parse_delta(age_header) or 0
    apparent = max(0.0, response_time - date) if date is not None else 0.0
    delay = max(0.0, response_time - request_time) if request_time is not None else 0.0
    corrected_initial = max(apparent, age_value + delay)
    resident = max(0.0, now - response_time)
    return int(corrected_initial + resident)


def decide(
    response: CacheControl,
    age: int,
    *,
    shared: bool = False,
    request: Optional[CacheControl] = None,
    expires_delta: Optional[int] = None,
    heuristic: Optional[int] = None,
) -> str:
    """Return ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``."""
    request = request or CacheControl()
    age = max(0, age)
    # no-store always wins, on either side.
    if response.no_store or request.no_store:
        return BYPASS
    # A shared cache must not reuse private responses.
    if shared and response.private:
        return BYPASS
    if response.no_cache or request.no_cache:
        return REVALIDATE
    base = freshness_lifetime(
        response, shared=shared, expires_delta=expires_delta, heuristic=heuristic
    )
    lifetime = base
    if request.max_age is not None:
        lifetime = min(lifetime, request.max_age)
    if request.min_fresh is not None:
        lifetime = max(0, lifetime - request.min_fresh)
    # Immutable responses ignore client-driven shortening while within lifetime.
    if response.immutable and age < base:
        return STORE_FRESH
    if age < lifetime:
        return STORE_FRESH
    staleness = age - lifetime
    if response.must_revalidate or (shared and response.proxy_revalidate):
        return REVALIDATE
    if request.max_stale_any or (
        request.max_stale is not None and staleness <= request.max_stale
    ):
        return SERVE_STALE
    if (
        response.stale_while_revalidate is not None
        and staleness < response.stale_while_revalidate
    ):
        return SERVE_STALE
    return REVALIDATE
