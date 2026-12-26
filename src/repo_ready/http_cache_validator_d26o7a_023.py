"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The module is pure: callers pass header strings and timestamps (integer
seconds) and receive a deterministic ``CacheDecision``. Nothing is fetched,
stored or read from the clock.

Malformed age directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``, and the ``Age`` header) never crash the parser.
A malformed directive is recorded in ``CacheControl.malformed`` and is
treated conservatively:

* a malformed ``max-age`` or ``s-maxage`` gives a freshness lifetime of 0;
* in a shared cache a malformed ``s-maxage`` does NOT fall back to
  ``max-age`` (the response is stale);
* a private cache ignores ``s-maxage`` entirely, malformed or not;
* a malformed ``stale-while-revalidate`` grants no stale window;
* a malformed request ``max-age`` forces revalidation;
* a malformed ``Age`` header contributes an age of 0.

Delta-seconds values above 2**31 are clamped to 2**31 (RFC 9111, 1.2.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "AGE_LIMIT",
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age_value",
    "parse_cache_control",
]

AGE_LIMIT = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DIGITS = frozenset("0123456789")
_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-store", "no-cache", "private", "public", "immutable")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives. Names are case-insensitive."""

    no_store: bool = False
    no_cache: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    malformed: frozenset[str] = field(default_factory=frozenset)

    def is_malformed(self, name: str) -> bool:
        return name in self.malformed


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of ``decide``.

    ``action`` is one of ``store_fresh`` (store and serve from cache),
    ``serve_stale`` (serve a stale copy within stale-while-revalidate and
    refresh in the background), ``revalidate`` (store, but revalidate with the
    origin before use) or ``bypass`` (neither store nor serve from cache).
    """

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1]
    return value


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


def parse_age_value(value: Optional[str]) -> Optional[int]:
    """Parse a delta-seconds value.

    Accepts ASCII digits only, optionally wrapped in double quotes. Returns
    ``None`` when the value is missing, negative, non-integer or otherwise
    malformed. Values above 2**31 are clamped to 2**31.
    """
    if value is None:
        return None
    text = _unquote(value.strip())
    if not text or not all(ch in _DIGITS for ch in text):
        return None
    stripped = text.lstrip("0")
    if len(stripped) > len(str(AGE_LIMIT)):
        return AGE_LIMIT
    return min(int(stripped or "0"), AGE_LIMIT)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value. ``None`` or empty yields defaults."""
    if not header:
        return CacheControl()

    flags = {name: False for name in _FLAG_DIRECTIVES}
    ages: dict[str, Optional[int]] = {name: None for name in _AGE_DIRECTIVES}
    seen_raw: dict[str, list[Optional[str]]] = {}
    malformed: set[str] = set()

    for token in _split_directives(header):
        token = token.strip()
        if not token:
            continue
        name, sep, raw_value = token.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        value = raw_value.strip() if sep else None
        if name in flags:
            flags[name] = True
        elif name in ages:
            seen_raw.setdefault(name, []).append(value)
        # Unknown extension directives are ignored.

    for name, values in seen_raw.items():
        parsed = [parse_age_value(v) for v in values]
        if any(p is None for p in parsed) or len(set(parsed)) != 1:
            # Missing, malformed, or conflicting duplicate values.
            malformed.add(name)
        else:
            ages[name] = parsed[0]

    return CacheControl(
        no_store=flags["no-store"],
        no_cache=flags["no-cache"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        max_age=ages["max-age"],
        s_maxage=ages["s-maxage"],
        stale_while_revalidate=ages["stale-while-revalidate"],
        malformed=frozenset(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds for a parsed response Cache-Control.

    A shared cache uses a valid ``s-maxage`` in preference to ``max-age``.
    A malformed ``s-maxage`` in a shared cache yields 0 without falling back.
    A private cache ignores ``s-maxage`` completely.
    """
    if shared:
        if response.is_malformed("s-maxage"):
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if response.is_malformed("max-age"):
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: Optional[int] = None,
    age_header: Optional[str] = None,
) -> int:
    """Current age per RFC 9111, 4.2.3 (integer seconds).

    ``date`` is the parsed Date header; ``age_header`` is the raw Age header.
    A malformed Age header contributes 0.
    """
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = max(0, response_time - request_time)
    age_value = parse_age_value(age_header) or 0
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    *,
    request_cache_control: Optional[str],
    response_cache_control: Optional[str],
    shared: bool,
    request_time: int,
    response_time: int,
    now: int,
    date: Optional[int] = None,
    age_header: Optional[str] = None,
) -> CacheDecision:
    """Decide what a cache should do with a stored response.

    Precedence: no-store (request or response) and private-in-shared-cache
    give ``bypass`` before anything else. Then no-cache and the request
    max-age limit force ``revalidate``. Otherwise fresh responses are
    ``store_fresh``, and stale responses are ``serve_stale`` only inside the
    stale-while-revalidate window, or ``revalidate`` outside it.
    """
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(resp, shared=shared)
    age = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age_header=age_header,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store:
        return result(ACTION_BYPASS, "request no-store")
    if resp.no_store:
        return result(ACTION_BYPASS, "response no-store")
    if shared and resp.private:
        return result(ACTION_BYPASS, "private response in shared cache")
    if resp.no_cache:
        return result(ACTION_REVALIDATE, "response no-cache")
    if req.no_cache:
        return result(ACTION_REVALIDATE, "request no-cache")
    if req.is_malformed("max-age"):
        return result(ACTION_REVALIDATE, "malformed request max-age")
    if req.max_age is not None and age > req.max_age:
        return result(ACTION_REVALIDATE, "request max-age exceeded")
    if age < lifetime:
        return result(ACTION_STORE_FRESH, "fresh")

    staleness = age - lifetime
    window = resp.stale_while_revalidate
    if window is not None and staleness < window:
        return result(ACTION_SERVE_STALE, "stale within stale-while-revalidate")
    return result(ACTION_REVALIDATE, "stale")
