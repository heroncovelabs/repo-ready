"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

The module is pure: callers pass header values and timestamps (epoch seconds)
explicitly, so every decision is deterministic and easy to test.

Actions returned by :func:`decide_cache_action`:

* ``store_fresh``  - the response is fresh; store it and serve it as fresh.
* ``serve_stale``  - the response is stale but inside its
  ``stale-while-revalidate`` window; serve it and revalidate in the background.
* ``revalidate``   - the response must be validated with the origin before use.
* ``bypass``       - neither store nor serve from cache.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "AGE_LIMIT",
    "CacheControl",
    "CacheDecision",
    "parse_cache_control",
    "parse_delta_seconds",
    "freshness_lifetime",
    "current_age",
    "decide_cache_action",
]

# RFC 9111 1.2.2: delta-seconds above 2**31 are clamped to 2**31.
AGE_LIMIT = 2**31

_DIGITS = frozenset("0123456789")

ACTION_STORE_FRESH = "store_fresh"
ACTION_SERVE_STALE = "serve_stale"
ACTION_REVALIDATE = "revalidate"
ACTION_BYPASS = "bypass"

# Directives whose value is a delta-seconds integer.
_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")


@dataclass
class CacheControl:
    """Parsed Cache-Control directives. Names are case-insensitive."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    # Names of age directives whose value was missing, negative or non-digit.
    malformed: frozenset = field(default_factory=frozenset)
    # Every directive name seen, lowercased.
    directives: frozenset = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def _unquote(value: str) -> str:
    """Remove surrounding quotes and backslash escapes from a quoted-string."""
    inner = value[1:-1]
    out = []
    escaped = False
    for ch in inner:
        if escaped:
            out.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        else:
            out.append(ch)
    return "".join(out)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted-string."""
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
    return parts


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Parse a delta-seconds value.

    Returns the integer (clamped to ``AGE_LIMIT``) or ``None`` when the value is
    missing, negative, empty, or contains anything other than ASCII digits.
    A value wrapped in double quotes is accepted when its content is digits.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = _unquote(text)
    if not text or not all(ch in _DIGITS for ch in text):
        return None
    return min(int(text), AGE_LIMIT)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value. ``None`` or empty yields defaults.

    Never raises on malformed input; invalid age directives are recorded in
    ``CacheControl.malformed`` instead.
    """
    result = CacheControl()
    if not header:
        return result

    seen: dict[str, set] = {}
    malformed: set[str] = set()
    names: set[str] = set()
    for raw in _split_directives(header):
        item = raw.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        names.add(name)
        value = value.strip() if sep else None

        if name in _AGE_DIRECTIVES:
            parsed = parse_delta_seconds(value)
            if parsed is None:
                malformed.add(name)
            else:
                seen.setdefault(name, set()).add(parsed)
        elif name == "no-cache":
            result.no_cache = True
        elif name == "no-store":
            result.no_store = True
        elif name == "private":
            result.private = True
        elif name == "public":
            result.public = True
        elif name == "immutable":
            result.immutable = True
        elif name == "must-revalidate":
            result.must_revalidate = True

    # Conflicting duplicate age directives are invalid (RFC 9111 4.2.1).
    for name, values in seen.items():
        if len(values) > 1:
            malformed.add(name)
    for name in malformed:
        seen.pop(name, None)

    result.max_age = _single(seen, "max-age")
    result.s_maxage = _single(seen, "s-maxage")
    result.stale_while_revalidate = _single(seen, "stale-while-revalidate")
    result.malformed = frozenset(malformed)
    result.directives = frozenset(names)
    return result


def _single(seen: dict, name: str) -> Optional[int]:
    values = seen.get(name)
    if not values:
        return None
    return next(iter(values))


def freshness_lifetime(cc: CacheControl, shared: bool) -> int:
    """Freshness lifetime in seconds for a parsed response Cache-Control.

    Shared caches prefer ``s-maxage``. A malformed ``s-maxage`` yields 0 (the
    response is stale) and does not fall back to ``max-age``. Private caches
    ignore ``s-maxage`` entirely. A malformed ``max-age`` yields 0.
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
    age_value: Optional[int],
    now: float,
    *,
    date: Optional[float] = None,
    request_time: Optional[float] = None,
    response_time: Optional[float] = None,
) -> float:
    """Current age per RFC 9111 4.2.3.

    ``age_value`` is the parsed Age header (``None`` counts as 0). ``date`` is
    the origin Date as epoch seconds. Times default to ``now``.
    """
    if response_time is None:
        response_time = now
    if request_time is None:
        request_time = response_time
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    response_cache_control: Optional[str],
    request_cache_control: Optional[str] = None,
    *,
    shared: bool,
    now: float,
    age: Optional[str] = None,
    date: Optional[float] = None,
    request_time: Optional[float] = None,
    response_time: Optional[float] = None,
) -> CacheDecision:
    """Decide what a cache should do with a response.

    Precedence: ``no-store`` (request or response) always bypasses. A private
    response bypasses in a shared cache. Then ``no-cache`` and a malformed
    ``Age`` force revalidation. Then request ``max-age`` and freshness decide
    between ``store_fresh``, ``serve_stale`` (stale-while-revalidate, unless
    ``must-revalidate``) and ``revalidate``.
    """
    resp = parse_cache_control(response_cache_control)
    req = parse_cache_control(request_cache_control)
    lifetime = freshness_lifetime(resp, shared)

    if req.no_store:
        return CacheDecision(ACTION_BYPASS, "request no-store", lifetime, 0.0)
    if resp.no_store:
        return CacheDecision(ACTION_BYPASS, "response no-store", lifetime, 0.0)
    if shared and resp.private:
        return CacheDecision(
            ACTION_BYPASS, "private response in shared cache", lifetime, 0.0
        )

    age_value = parse_delta_seconds(age) if age is not None else None
    age_malformed = age is not None and age_value is None
    age_for_calc = None if age_malformed else age_value
    cur = current_age(
        age_for_calc,
        now,
        date=date,
        request_time=request_time,
        response_time=response_time,
    )

    if resp.no_cache:
        return CacheDecision(ACTION_REVALIDATE, "response no-cache", lifetime, cur)
    if req.no_cache:
        return CacheDecision(ACTION_REVALIDATE, "request no-cache", lifetime, cur)
    if age_malformed:
        # Cannot trust the age, so the response cannot be proven fresh.
        return CacheDecision(ACTION_REVALIDATE, "malformed Age", lifetime, cur)
    if "max-age" in req.malformed:
        return CacheDecision(
            ACTION_REVALIDATE, "malformed request max-age", lifetime, cur
        )
    if req.max_age is not None and cur > req.max_age:
        return CacheDecision(
            ACTION_REVALIDATE, "request max-age exceeded", lifetime, cur
        )

    if cur < lifetime:
        return CacheDecision(ACTION_STORE_FRESH, "fresh", lifetime, cur)

    swr = resp.stale_while_revalidate
    if swr is not None and not resp.must_revalidate:
        if cur - lifetime <= swr:
            return CacheDecision(
                ACTION_SERVE_STALE, "stale-while-revalidate", lifetime, cur
            )
    return CacheDecision(ACTION_REVALIDATE, "stale", lifetime, cur)
