"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure, stdlib-only helpers. Times are plain epoch seconds (floats or ints) so
callers decide where they come from; nothing here reads the clock.

Age-valued directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``,
``max-stale``, ``min-fresh``) and the ``Age`` header must be a non-negative
decimal integer, optionally wrapped in double quotes. Values above 2**31 are
clamped to 2**31 (RFC 9111, 1.2.2). Anything else is *malformed*: it is
recorded in ``CacheControl.malformed`` and never raises.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_AGE_DIRECTIVES = (
    "max-age",
    "s-maxage",
    "stale-while-revalidate",
    "max-stale",
    "min-fresh",
)

_DIGITS = frozenset("0123456789")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives. Names are case-insensitive."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    max_stale: Optional[int] = None
    min_fresh: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    # Names of age directives that were present but malformed.
    malformed: frozenset = field(default_factory=frozenset)
    # Every directive name seen, lowercased.
    directives: frozenset = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def parse_delta_seconds(raw: Optional[str]) -> Optional[int]:
    """Return the integer value of an age token, or None if malformed.

    ``None`` input (directive without a value) is malformed too; callers that
    want "absent" must check presence themselves.
    """
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    if not value or not all(ch in _DIGITS for ch in value):
        return None
    stripped = value.lstrip("0")
    if len(stripped) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(stripped or "0"), MAX_DELTA_SECONDS)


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
    return [p.strip() for p in parts if p.strip()]


def parse_cache_control(header: Optional[str] | list[str] | tuple[str, ...] = None) -> CacheControl:
    """Parse one Cache-Control header value, or several field lines.

    Never raises on bad input. Repeated age directives with conflicting values
    are treated as malformed.
    """
    if header is None:
        return CacheControl()
    if isinstance(header, (list, tuple)):
        header = ",".join(h for h in header if h)

    ages: dict[str, Optional[int]] = {}
    malformed: set[str] = set()
    names: set[str] = set()
    flags = {"no-cache": False, "no-store": False, "private": False,
             "public": False, "immutable": False}

    for part in _split_directives(str(header)):
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        names.add(name)
        if name in flags:
            flags[name] = True
            continue
        if name in _AGE_DIRECTIVES:
            parsed = parse_delta_seconds(value) if sep else None
            if parsed is None:
                malformed.add(name)
                ages.setdefault(name, None)
                continue
            if name in ages and ages[name] is not None and ages[name] != parsed:
                malformed.add(name)
                ages[name] = None
                continue
            if name in ages and ages[name] is None:
                # Already malformed; a later valid value does not repair it.
                continue
            ages[name] = parsed

    def age(name: str) -> Optional[int]:
        return None if name in malformed else ages.get(name)

    return CacheControl(
        max_age=age("max-age"),
        s_maxage=age("s-maxage"),
        stale_while_revalidate=age("stale-while-revalidate"),
        max_stale=age("max-stale"),
        min_fresh=age("min-fresh"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        malformed=frozenset(malformed),
        directives=frozenset(names),
    )


def parse_age_header(raw: Optional[str]) -> int:
    """Parse the ``Age`` response header. Missing or malformed means 0."""
    return parse_delta_seconds(raw) or 0


def freshness_lifetime(cc: CacheControl, shared: bool) -> int:
    """Explicit freshness lifetime in seconds (RFC 9111, 4.2.1).

    Shared caches use ``s-maxage`` when it is valid. A malformed ``s-maxage``
    yields 0 (stale) and does not fall back to ``max-age``. Private caches
    ignore ``s-maxage`` entirely. With no explicit lifetime, heuristic
    freshness is not modelled and the result is 0.
    """
    if shared:
        if "s-maxage" in cc.malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed:
        return 0
    return cc.max_age if cc.max_age is not None else 0


def current_age(
    *,
    age_header: int,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[float] = None,
) -> float:
    """Current age of a stored response (RFC 9111, 4.2.3)."""
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_header + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    *,
    response_cc: CacheControl,
    request_cc: Optional[CacheControl] = None,
    shared: bool,
    age_header: int = 0,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[float] = None,
) -> CacheDecision:
    """Choose a cache action for a stored response and an incoming request.

    Precedence:
      1. ``no-store`` on the request or response -> bypass.
      2. A private response in a shared cache -> bypass.
      3. ``no-cache`` on the request or response -> revalidate.
      4. Fresh (age below lifetime and within any request ``max-age``)
         -> store_fresh.
      5. Stale but inside ``stale-while-revalidate`` -> serve_stale.
      6. Otherwise -> revalidate.
    """
    req = request_cc or CacheControl()
    lifetime = freshness_lifetime(response_cc, shared)
    age = current_age(
        age_header=age_header,
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if req.no_store or response_cc.no_store:
        return result(ACTION_BYPASS, "no-store")
    if shared and response_cc.private:
        return result(ACTION_BYPASS, "private response in shared cache")
    if req.no_cache or response_cc.no_cache:
        return result(ACTION_REVALIDATE, "no-cache")
    if "max-age" in req.malformed:
        return result(ACTION_REVALIDATE, "malformed request max-age")
    if age < lifetime:
        if req.max_age is not None and age > req.max_age:
            return result(ACTION_REVALIDATE, "request max-age exceeded")
        return result(ACTION_STORE_FRESH, "fresh")
    swr = response_cc.stale_while_revalidate or 0
    if swr and age < lifetime + swr:
        return result(ACTION_SERVE_STALE, "stale-while-revalidate window")
    return result(ACTION_REVALIDATE, "stale")
