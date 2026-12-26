"""RFC 9111 Cache-Control parsing and freshness / revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value. Directive names are case-insensitive and
numeric arguments may be quoted. A numeric directive is *malformed* when it is
missing, negative, or contains anything other than the digits ``0``-``9``;
malformed values are recorded instead of raising.

``decide`` evaluates a stored response for one request and returns one of the
deterministic actions in :data:`ACTIONS`:

* ``bypass``      - no-store applies (request or response), or a shared cache
                    may not keep a ``private`` response; do not use or store.
* ``store_fresh`` - the response is fresh and may be served/stored as fresh.
* ``serve_stale`` - the response is stale but within its
                    ``stale-while-revalidate`` window; serve it while
                    revalidating in the background.
* ``revalidate``  - the response must be validated with the origin first.

Numeric delta-seconds above ``2**31`` count as ``2**31``. Time values are
integer epoch seconds supplied by the caller, so results are deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_DELTA_SECONDS = 2**31
SHARED = "shared"
PRIVATE = "private"
CACHE_TYPES = (SHARED, PRIVATE)

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DIGITS = re.compile(r"[0-9]+")
_NUMERIC_NAMES = ("max-age", "s-maxage", "stale-while-revalidate")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives. Absent numeric directives are ``None``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    # Names of numeric directives whose value was missing or malformed.
    malformed: frozenset[str] = field(default_factory=frozenset)
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False

    def is_malformed(self, name: str) -> bool:
        return name in self.malformed


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside quoted-strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
        if escaped:
            buf.append(ch)
            escaped = False
        elif in_quotes and ch == "\\":
            buf.append(ch)
            escaped = True
        elif ch == '"':
            in_quotes = not in_quotes
            buf.append(ch)
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip(" \t") for p in parts if p.strip(" \t")]


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        return re.sub(r"\\(.)", r"\1", inner)
    return value


def _parse_delta(raw: str) -> int | None:
    """Return the clamped delta-seconds for ``raw`` or ``None`` if malformed."""
    if not _DIGITS.fullmatch(raw):
        return None
    digits = raw.lstrip("0")
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        # Certainly above the cap; also avoids int() digit-count limits.
        return MAX_DELTA_SECONDS
    return min(int(digits or "0"), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value. ``None``/empty yields no directives."""
    if not header:
        return CacheControl()

    numeric_raw: dict[str, list[str | None]] = {}
    flags: set[str] = set()
    for token in _split_directives(header):
        name, sep, value = token.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if sep:
            value = _unquote(value)
        else:
            value = None
        if name in _NUMERIC_NAMES:
            numeric_raw.setdefault(name, []).append(value)
        else:
            flags.add(name)

    resolved: dict[str, int | None] = {}
    malformed: set[str] = set()
    for name, raws in numeric_raw.items():
        # Repeated numeric directives must agree; a conflict is malformed.
        if len(set(raws)) != 1:
            malformed.add(name)
            resolved[name] = None
            continue
        raw = raws[0]
        value = None if raw is None else _parse_delta(raw)
        if value is None:
            malformed.add(name)
        resolved[name] = value

    return CacheControl(
        max_age=resolved.get("max-age"),
        s_maxage=resolved.get("s-maxage"),
        stale_while_revalidate=resolved.get("stale-while-revalidate"),
        malformed=frozenset(malformed),
        # Directives with a field-name argument (e.g. no-cache="Set-Cookie")
        # are treated as applying to the whole response (the conservative choice).
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
    )


def parse_age(header: str | None) -> tuple[int | None, bool]:
    """Parse an ``Age`` header. Returns ``(seconds, malformed)``.

    An absent header gives ``(None, False)``; a malformed one gives
    ``(None, True)`` so the caller can treat the response as stale.
    """
    if header is None:
        return None, False
    value = _parse_delta(header.strip())
    if value is None:
        return None, True
    return value, False


def freshness_lifetime(cc: CacheControl, cache_type: str) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache uses ``s-maxage`` when present; a malformed ``s-maxage``
    yields 0 and never falls back to ``max-age``. A private cache ignores
    ``s-maxage`` entirely. A malformed ``max-age`` yields 0.
    """
    _check_cache_type(cache_type)
    if cache_type == SHARED:
        if cc.is_malformed("s-maxage"):
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if cc.is_malformed("max-age"):
        return 0
    if cc.max_age is not None:
        return cc.max_age
    return 0


def current_age(
    *,
    age: int | None,
    date: int | None,
    response_time: int,
    now: int,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    ``age`` is the parsed ``Age`` header, ``date`` the parsed ``Date`` header
    as epoch seconds, ``response_time`` and ``now`` epoch seconds.
    """
    apparent_age = max(0, response_time - date) if date is not None else 0
    corrected_initial_age = max(apparent_age, age or 0)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request_cache_control: str | None,
    response_cache_control: str | None,
    *,
    cache_type: str,
    response_time: int,
    now: int,
    age_header: str | None = None,
    date: int | None = None,
) -> CacheDecision:
    """Choose a cache action for a stored response serving one request."""
    _check_cache_type(cache_type)
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)
    age_value, age_malformed = parse_age(age_header)
    lifetime = freshness_lifetime(resp, cache_type)
    age = current_age(age=age_value, date=date, response_time=response_time, now=now)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store:
        return result(BYPASS, "request no-store")
    if resp.no_store:
        return result(BYPASS, "response no-store")
    if cache_type == SHARED and resp.private:
        return result(BYPASS, "private response in shared cache")

    if req.is_malformed("max-age"):
        return result(REVALIDATE, "malformed request max-age")
    if req.no_cache:
        return result(REVALIDATE, "request no-cache")
    if resp.no_cache:
        return result(REVALIDATE, "response no-cache")
    if age_malformed:
        return result(REVALIDATE, "malformed Age header")

    if age < lifetime:
        if req.max_age is not None and age > req.max_age:
            return result(REVALIDATE, "request max-age exceeded")
        return result(STORE_FRESH, "fresh")

    if resp.must_revalidate:
        return result(REVALIDATE, "stale and must-revalidate")
    swr = resp.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")


def _check_cache_type(cache_type: str) -> None:
    if cache_type not in CACHE_TYPES:
        raise ValueError(f"cache_type must be one of {CACHE_TYPES}, got {cache_type!r}")
