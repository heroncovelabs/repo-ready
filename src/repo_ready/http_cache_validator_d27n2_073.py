"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The module is pure: it takes header strings and numbers and returns a
decision.  It performs no I/O and never raises on malformed input; malformed
delta-seconds directives are recorded in ``CacheControl.malformed`` and are
handled conservatively (the response counts as stale).

Delta-seconds values are ASCII digits only (optionally wrapped in double
quotes). Values above ``2**31`` are clamped to ``2**31`` (RFC 9111, 1.2.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Tuple

__all__ = [
    "DELTA_SECONDS_MAX",
    "CacheControl",
    "CacheDecision",
    "parse_cache_control",
    "parse_delta_seconds",
    "freshness_lifetime",
    "current_age",
    "decide",
]

DELTA_SECONDS_MAX = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_KNOWN = frozenset(_DELTA_DIRECTIVES + _FLAG_DIRECTIVES)

_ASCII_DIGITS = frozenset("0123456789")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives. Names are lower-cased.

    ``values`` holds the delta-seconds directives that parsed successfully
    (already clamped). ``flags`` holds presence of the boolean directives and
    of the argument-taking ``no-cache``/``private`` forms. ``malformed`` holds
    the names of delta-seconds directives whose argument is missing, negative,
    or not ASCII digits, or that appear with conflicting values.
    """

    values: Mapping[str, int] = field(default_factory=dict)
    flags: frozenset = frozenset()
    malformed: frozenset = frozenset()

    def has(self, name: str) -> bool:
        return name in self.flags

    def is_malformed(self, name: str) -> bool:
        return name in self.malformed


def parse_delta_seconds(raw: Optional[str]) -> Optional[int]:
    """Return the clamped delta-seconds value, or ``None`` if malformed.

    Accepts only ASCII digits, optionally surrounded by double quotes and
    optional surrounding whitespace. Anything else (empty, sign, decimal
    point, letters, non-ASCII digits) is malformed.
    """
    if raw is None:
        return None
    text = raw.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not text or not all(ch in _ASCII_DIGITS for ch in text):
        return None
    # Avoid int() on huge strings: anything with more digits than the cap
    # (after stripping leading zeros) is clamped without conversion.
    stripped = text.lstrip("0")
    if len(stripped) > len(str(DELTA_SECONDS_MAX)):
        return DELTA_SECONDS_MAX
    return min(int(stripped or "0"), DELTA_SECONDS_MAX)


def _split_directives(header: str) -> Tuple[str, ...]:
    """Split on commas that are outside double-quoted strings."""
    parts = []
    buf = []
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
    return tuple(p.strip() for p in parts if p.strip())


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a request or response Cache-Control header value.

    Never raises. ``None`` or empty input yields no directives. Unknown
    directives are ignored.
    """
    if not header:
        return CacheControl()

    raw_values: dict = {}
    flags = set()
    malformed = set()

    for item in _split_directives(str(header)):
        name, sep, arg = item.partition("=")
        name = name.strip().lower()
        arg = arg.strip() if sep else None
        if name in _DELTA_DIRECTIVES:
            parsed = parse_delta_seconds(arg)
            if parsed is None:
                malformed.add(name)
                continue
            if name in raw_values and raw_values[name] != parsed:
                malformed.add(name)
                continue
            raw_values[name] = parsed
        elif name in ("no-cache", "private"):
            # Field-qualified forms are treated as the whole-response form,
            # which is the conservative reading.
            flags.add(name)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
        # Unknown directives are ignored (RFC 9111, 5.2.3).

    # A delta-seconds name that was ever malformed must not be trusted even
    # if a later duplicate parsed cleanly.
    for name in list(raw_values):
        if name in malformed:
            del raw_values[name]

    return CacheControl(
        values=dict(raw_values),
        flags=frozenset(flags),
        malformed=frozenset(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (0 means already stale).

    Shared caches use ``s-maxage`` in preference to ``max-age``. A malformed
    ``s-maxage`` in a shared cache makes the response stale and does not fall
    back to ``max-age``. Private caches ignore ``s-maxage`` entirely.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and "s-maxage" in response.values:
        return response.values["s-maxage"]
    if "max-age" in response.malformed:
        return 0
    return response.values.get("max-age", 0)


def current_age(
    *,
    age_header: Optional[str] = None,
    apparent_age: float = 0.0,
    resident_time: float = 0.0,
) -> float:
    """Return the current age of a stored response in seconds.

    ``age_header`` is the raw Age header value. A malformed Age header is
    treated as saturated (the response is considered maximally old), which
    keeps the cache conservative. ``apparent_age`` is the caller's estimate
    from Date/response_time; ``resident_time`` is how long the entry has been
    held locally.
    """
    if age_header is None:
        corrected_initial = max(0.0, float(apparent_age))
    else:
        parsed = parse_delta_seconds(age_header)
        if parsed is None:
            parsed = DELTA_SECONDS_MAX
        corrected_initial = max(float(parsed), float(apparent_age))
    return corrected_initial + max(0.0, float(resident_time))


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def decide(
    request_cache_control: Optional[str],
    response_cache_control: Optional[str],
    *,
    shared: bool = True,
    age_header: Optional[str] = None,
    apparent_age: float = 0.0,
    resident_time: float = 0.0,
) -> CacheDecision:
    """Decide what a cache should do with a stored or incoming response.

    Actions:
      * ``bypass``: do not store or serve from cache (no-store, or a private
        response in a shared cache).
      * ``store_fresh``: the response is fresh; store it and serve it.
      * ``serve_stale``: the response is stale but within its
        stale-while-revalidate window; serve it while revalidating.
      * ``revalidate``: the response must be revalidated with the origin.

    Precedence: no-store (request or response) > private-in-shared >
    no-cache (request or response) > freshness.
    """
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)
    lifetime = freshness_lifetime(resp, shared=shared)
    age = current_age(
        age_header=age_header,
        apparent_age=apparent_age,
        resident_time=resident_time,
    )

    def done(action: str, reason: str) -> CacheDecision:
        return CacheDecision(
            action=action,
            freshness_lifetime=lifetime,
            current_age=age,
            reason=reason,
        )

    if req.has("no-store"):
        return done(ACTION_BYPASS, "request no-store")
    if resp.has("no-store"):
        return done(ACTION_BYPASS, "response no-store")
    if shared and resp.has("private"):
        return done(ACTION_BYPASS, "private response in shared cache")
    if req.has("no-cache"):
        return done(ACTION_REVALIDATE, "request no-cache")
    if resp.has("no-cache"):
        return done(ACTION_REVALIDATE, "response no-cache")

    if age < lifetime:
        return done(ACTION_STORE_FRESH, "fresh")

    swr = resp.values.get("stale-while-revalidate")
    if swr is not None and age - lifetime <= swr:
        return done(ACTION_SERVE_STALE, "stale within stale-while-revalidate")
    if "stale-while-revalidate" in resp.malformed:
        return done(ACTION_REVALIDATE, "malformed stale-while-revalidate")
    return done(ACTION_REVALIDATE, "stale")
