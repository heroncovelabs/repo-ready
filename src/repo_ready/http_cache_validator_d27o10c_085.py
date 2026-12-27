"""RFC 9111 Cache-Control parsing and cache decision engine.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a ``CacheControl`` record.  Directive names are matched case-insensitively.

Numeric directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) take
digits only, optionally wrapped in double quotes.  A value that is missing,
negative, or contains anything other than the digits 0-9 is *malformed*: it is
recorded in ``CacheControl.malformed`` and never raises.  Values above 2**31
are clamped to 2**31 (RFC 9111, section 1.2.2).

``decide_cache_action`` chooses one of four deterministic actions:

* ``bypass``       - the response must not be stored or served from the cache
                     (``no-store`` on either side, or ``private`` for a shared
                     cache).
* ``store_fresh``  - the response is storable and fresh; serve it directly.
* ``serve_stale``  - the response is stale but inside its
                     ``stale-while-revalidate`` window; serve it while
                     revalidating in the background.
* ``revalidate``   - the cached copy may not be used without validation.

Freshness lifetime (RFC 9111, section 4.2.1): a shared cache uses ``s-maxage``
when that directive is present, and a private cache ignores it.  A malformed
``s-maxage`` in a shared cache gives a lifetime of zero, so the response is
stale; it does not fall back to ``max-age``.  A missing or malformed
``max-age`` also gives zero.  Heuristic freshness is not modelled.

A malformed ``Age`` header is ignored (treated as 0) and reported in the
decision's ``malformed`` tuple.  No header value is echoed into messages.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

MAX_DELTA_SECONDS = 2**31
ACTIONS = frozenset({"bypass", "store_fresh", "serve_stale", "revalidate"})
_DIGITS = re.compile(r"[0-9]+")
_NUMERIC_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_BOOLEAN_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "immutable",
    "private",
    "public",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``present`` holds every recognised directive name that appeared.
    ``malformed`` holds numeric directive names whose value was missing,
    negative, non-digit, or conflicting with a duplicate.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    present: frozenset[str] = frozenset()
    malformed: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of ``decide_cache_action``."""

    action: str
    freshness_lifetime_s: int
    current_age_s: float
    is_fresh: bool
    reason: str
    malformed: tuple[str, ...] = field(default_factory=tuple)


def _split_directives(value: str) -> list[tuple[str, str | None]]:
    """Split a header on commas outside quoted strings into (name, value) pairs."""
    items: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in value:
        if escaped:
            buf.append(ch)
            escaped = False
        elif in_quotes and ch == "\\":
            buf.append(ch)
            escaped = True
        elif ch == '"':
            buf.append(ch)
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            items.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    items.append("".join(buf))

    pairs: list[tuple[str, str | None]] = []
    for item in items:
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            name, _, raw = item.partition("=")
            pairs.append((name.strip().lower(), raw.strip()))
        else:
            pairs.append((item.lower(), None))
    return pairs


def _parse_delta(raw: str | None) -> int | None:
    """Return a clamped non-negative integer, or None if the value is malformed."""
    if raw is None:
        return None
    text = raw
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value. ``None`` or empty yields no directives."""
    if not isinstance(header, str) or not header.strip():
        return CacheControl()

    numeric_raw: dict[str, list[str | None]] = {name: [] for name in _NUMERIC_DIRECTIVES}
    booleans: set[str] = set()
    present: set[str] = set()
    for name, raw in _split_directives(header):
        if name in numeric_raw:
            present.add(name)
            numeric_raw[name].append(raw)
        elif name in _BOOLEAN_DIRECTIVES:
            present.add(name)
            booleans.add(name)

    values: dict[str, int | None] = {}
    malformed: set[str] = set()
    for name, raws in numeric_raw.items():
        if not raws:
            values[name] = None
            continue
        parsed = [_parse_delta(raw) for raw in raws]
        if any(p is None for p in parsed) or len(set(parsed)) > 1:
            malformed.add(name)
            values[name] = None
        else:
            values[name] = parsed[0]

    return CacheControl(
        max_age=values["max-age"],
        s_maxage=values["s-maxage"],
        stale_while_revalidate=values["stale-while-revalidate"],
        no_cache="no-cache" in booleans,
        no_store="no-store" in booleans,
        must_revalidate="must-revalidate" in booleans,
        immutable="immutable" in booleans,
        private="private" in booleans,
        public="public" in booleans,
        present=frozenset(present),
        malformed=frozenset(malformed),
    )


def parse_age(header: str | None) -> tuple[int, bool]:
    """Parse an ``Age`` header value.

    Returns ``(seconds, malformed)``.  A missing header gives ``(0, False)``.
    A malformed header gives ``(0, True)``: it is rejected, not raised.
    """
    if header is None:
        return 0, False
    value = _parse_delta(header.strip())
    if value is None:
        return 0, True
    return value, False


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response's directives."""
    if shared and "s-maxage" in cc.present:
        return cc.s_maxage if cc.s_maxage is not None else 0
    return cc.max_age if cc.max_age is not None else 0


def decide_cache_action(
    *,
    shared: bool,
    request_cache_control: str | None = None,
    response_cache_control: str | None = None,
    age_header: str | None = None,
    resident_time_s: float = 0.0,
) -> CacheDecision:
    """Choose a cache action for a stored or incoming response.

    ``shared`` selects shared-cache rules (``s-maxage`` applies, ``private``
    responses are not stored).  ``resident_time_s`` is how long the response
    has been held by this cache.  Current age is the ``Age`` header plus
    ``resident_time_s``.
    """
    if isinstance(resident_time_s, bool) or not isinstance(resident_time_s, (int, float)):
        raise ValueError("resident_time_s must be a number")
    if not math.isfinite(resident_time_s) or resident_time_s < 0:
        raise ValueError("resident_time_s must be finite and non-negative")

    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)
    age_value, age_malformed = parse_age(age_header)

    malformed = tuple(
        sorted(
            [f"request:{name}" for name in req.malformed]
            + [f"response:{name}" for name in resp.malformed]
            + (["age"] if age_malformed else [])
        )
    )
    lifetime = freshness_lifetime(resp, shared=shared)
    current_age = float(age_value) + float(resident_time_s)

    def done(action: str, reason: str, fresh: bool) -> CacheDecision:
        return CacheDecision(
            action=action,
            freshness_lifetime_s=lifetime,
            current_age_s=current_age,
            is_fresh=fresh,
            reason=reason,
            malformed=malformed,
        )

    if req.no_store:
        return done("bypass", "request no-store", False)
    if resp.no_store:
        return done("bypass", "response no-store", False)
    if shared and resp.private:
        return done("bypass", "private response not storable by shared cache", False)
    if req.no_cache:
        return done("revalidate", "request no-cache", False)
    if resp.no_cache:
        return done("revalidate", "response no-cache", False)
    if req.max_age is not None and current_age > req.max_age:
        return done("revalidate", "request max-age exceeded", False)
    if current_age < lifetime:
        return done("store_fresh", "fresh", True)
    swr = resp.stale_while_revalidate or 0
    if not resp.must_revalidate and current_age < lifetime + swr:
        return done("serve_stale", "stale-while-revalidate window", False)
    return done("revalidate", "stale", False)
