"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` (directive names are case-insensitive, quoted
arguments are honoured).  ``freshness_lifetime`` and ``current_age`` apply the
RFC 9111 rules for shared and private caches, and ``decide_cache_action``
returns one of four deterministic actions:

* ``store_fresh`` - the response may be stored and served without revalidation.
* ``revalidate`` - the cached copy (or origin response) must be validated with
  the origin before it may be used.
* ``serve_stale`` - a stale response may be served while it is revalidated in
  the background (``stale-while-revalidate``).
* ``bypass`` - the response must not be stored or served from the cache.

Delta-seconds values are digits only (optionally in quotes).  Values above
``2**31`` are clamped to ``2**31``.  A malformed directive (missing value,
negative, non-integer) is recorded in ``CacheControl.malformed`` and never
raises; the decision logic treats it conservatively (see the functions below).
Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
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
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
    "parse_delta_seconds",
]

MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_RE = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})


@dataclass
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``directives`` maps each lower-cased directive name to its raw argument
    (``None`` when it has none).  ``malformed`` holds the names of delta-seconds
    directives whose value is missing, negative, non-integer or conflicts with
    a repeated occurrence.
    """

    directives: dict[str, Optional[str]] = field(default_factory=dict)
    malformed: frozenset[str] = frozenset()
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False

    def has(self, name: str) -> bool:
        return name.lower() in self.directives


def parse_delta_seconds(value: Optional[str]) -> tuple[Optional[int], bool]:
    """Parse a delta-seconds argument.

    Returns ``(seconds, malformed)``.  Accepts digits only, optionally wrapped
    in double quotes; values above ``2**31`` are clamped.  ``None``, empty,
    negative or non-integer values give ``(None, True)``.
    """
    if value is None:
        return None, True
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DELTA_RE.fullmatch(text):
        return None, True
    return min(int(text), MAX_DELTA_SECONDS), False


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quote = False
    escaped = False
    for ch in header:
        if escaped:
            buf.append(ch)
            escaped = False
        elif in_quote and ch == "\\":
            escaped = True
        elif ch == '"':
            in_quote = not in_quote
            buf.append(ch)
        elif ch == "," and not in_quote:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value.  ``None`` or empty yields no directives."""
    cc = CacheControl()
    if not header:
        return cc
    malformed: set[str] = set()
    for part in _split_directives(header):
        part = part.strip()
        if not part:
            continue
        name, has_eq, raw = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        value: Optional[str] = raw.strip() if has_eq else None
        if name in cc.directives:
            # Repeated delta-seconds directives with different values are invalid.
            if name in _DELTA_DIRECTIVES and cc.directives[name] != value:
                malformed.add(name)
            continue
        cc.directives[name] = value
    for name in _DELTA_DIRECTIVES:
        if name not in cc.directives:
            continue
        seconds, bad = parse_delta_seconds(cc.directives[name])
        if bad:
            malformed.add(name)
        elif name == "max-age":
            cc.max_age = seconds
        elif name == "s-maxage":
            cc.s_maxage = seconds
        elif name == "stale-while-revalidate":
            cc.stale_while_revalidate = seconds
    cc.malformed = frozenset(malformed)
    # A malformed max-age or s-maxage must not be used as a lifetime.
    if "max-age" in malformed:
        cc.max_age = None
    if "s-maxage" in malformed:
        cc.s_maxage = None
    if "stale-while-revalidate" in malformed:
        cc.stale_while_revalidate = None
    cc.no_cache = cc.has("no-cache")
    cc.no_store = cc.has("no-store")
    cc.must_revalidate = cc.has("must-revalidate")
    cc.proxy_revalidate = cc.has("proxy-revalidate")
    cc.private = cc.has("private")
    cc.public = cc.has("public")
    cc.immutable = cc.has("immutable")
    return cc


def parse_age_header(value: Optional[str]) -> Optional[int]:
    """Parse an ``Age`` header.

    Returns ``None`` when the header is absent.  A malformed value (negative,
    non-integer) is treated as ``2**31``, i.e. maximally old, so the response
    is considered stale rather than fresh.
    """
    if value is None:
        return None
    seconds, bad = parse_delta_seconds(value)
    return MAX_DELTA_SECONDS if bad else seconds


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response.

    In a shared cache a valid ``s-maxage`` overrides ``max-age``; a malformed
    ``s-maxage`` gives lifetime 0 and does not fall back to ``max-age``.  A
    private cache ignores ``s-maxage`` entirely.  A malformed ``max-age`` gives 0.
    """
    if shared:
        if "s-maxage" in cc.malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed or cc.max_age is None:
        return 0
    return cc.max_age


def current_age(age_header: Optional[str], resident_seconds: float) -> float:
    """Return the current age: the ``Age`` header value plus time spent in the cache."""
    base = parse_age_header(age_header) or 0
    return base + max(0.0, float(resident_seconds))


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def decide_cache_action(
    response_cache_control: Optional[str],
    *,
    request_cache_control: Optional[str] = None,
    age_header: Optional[str] = None,
    resident_seconds: float = 0.0,
    shared: bool = True,
) -> CacheDecision:
    """Decide what a cache must do with a response.

    Precedence: ``no-store`` (request or response) always yields ``bypass``,
    even when the response would otherwise be fresh.  A ``private`` response
    is bypassed by a shared cache.  Then, in order: response ``no-cache``
    revalidates; request ``no-cache`` revalidates unless the response is
    ``immutable`` and fresh; a request ``max-age`` the response age exceeds
    revalidates; fresh responses are stored; stale responses revalidate unless
    ``stale-while-revalidate`` covers the staleness (and ``must-revalidate`` /
    ``proxy-revalidate`` do not forbid it), in which case they are served stale.
    """
    resp = parse_cache_control(response_cache_control)
    req = parse_cache_control(request_cache_control)
    lifetime = freshness_lifetime(resp, shared=shared)
    age = current_age(age_header, resident_seconds)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store:
        return result(ACTION_BYPASS, "request no-store")
    if resp.no_store:
        return result(ACTION_BYPASS, "response no-store")
    if shared and resp.private:
        return result(ACTION_BYPASS, "private response in shared cache")

    fresh = age < lifetime
    if resp.no_cache:
        return result(ACTION_REVALIDATE, "response no-cache")
    if req.no_cache:
        if resp.immutable and fresh:
            return result(ACTION_STORE_FRESH, "immutable response on request no-cache")
        return result(ACTION_REVALIDATE, "request no-cache")
    if req.max_age is not None and age > req.max_age:
        return result(ACTION_REVALIDATE, "older than request max-age")
    if fresh:
        return result(ACTION_STORE_FRESH, "fresh")

    if resp.must_revalidate or (shared and resp.proxy_revalidate):
        return result(ACTION_REVALIDATE, "stale and must-revalidate")
    swr = resp.stale_while_revalidate or 0
    if swr > 0 and age - lifetime <= swr:
        return result(ACTION_SERVE_STALE, "within stale-while-revalidate")
    return result(ACTION_REVALIDATE, "stale")
