"""RFC 9111 Cache-Control parsing and cache decision engine.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are case-insensitive.  Parsing
never raises: a delta-seconds directive (``max-age``, ``s-maxage``,
``stale-while-revalidate``) whose value is missing, negative, or contains
anything other than ASCII digits (optionally wrapped in double quotes) is
recorded in ``CacheControl.malformed`` instead.

Delta-seconds values above ``2**31`` are clamped to ``2**31`` (RFC 9111,
section 1.2.2).

``freshness_lifetime`` and ``decide`` implement the rules used to choose a
cache action:

* a shared cache uses ``s-maxage`` when it is valid; a private cache ignores
  ``s-maxage`` entirely;
* a malformed ``max-age`` gives a lifetime of 0, and a malformed ``s-maxage``
  in a shared cache also gives 0 and never falls back to ``max-age``;
* ``no-store`` (request or response) and, for shared caches, ``private``
  always win: the action is ``bypass``;
* ``no-cache`` (request or response) forces ``revalidate``;
* a response younger than its lifetime is ``store_fresh``;
* a stale response may be ``serve_stale`` while revalidating, but only inside
  its ``stale-while-revalidate`` window and never when ``must-revalidate`` is
  present; otherwise it is ``revalidate``.

Freshness is computed from Cache-Control only.  Expires and heuristic
freshness are not modelled, so a response without a usable lifetime is stale.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

__all__ = [
    "MAX_DELTA_SECONDS",
    "STORE_FRESH",
    "REVALIDATE",
    "SERVE_STALE",
    "BYPASS",
    "CacheControl",
    "parse_cache_control",
    "parse_delta_seconds",
    "current_age",
    "freshness_lifetime",
    "decide",
]

MAX_DELTA_SECONDS = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "must-revalidate", "immutable", "private", "public"}
)
_DIGITS_RE = re.compile(r"[0-9]+")
_OWS = " \t"


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    ``malformed`` lists the names of delta-seconds directives whose value was
    invalid or conflicted with another occurrence of the same directive.  A
    malformed directive's value field is left as ``None``.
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
    malformed: frozenset[str] = field(default_factory=frozenset)


def parse_delta_seconds(raw: str | None) -> int:
    """Return a delta-seconds value, clamped to ``MAX_DELTA_SECONDS``.

    Raises ``ValueError`` if ``raw`` is missing, empty, negative, or holds
    anything other than ASCII digits, optionally wrapped in double quotes.
    """
    if not isinstance(raw, str):
        raise ValueError("delta-seconds value is missing")
    value = raw.strip(_OWS)
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS_RE.fullmatch(value):
        raise ValueError("delta-seconds value must contain only digits")
    return min(int(value), MAX_DELTA_SECONDS)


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
    return [p.strip(_OWS) for p in parts if p.strip(_OWS)]


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value.  Never raises.

    ``None`` or a non-string yields an empty :class:`CacheControl`.
    """
    if not isinstance(header, str):
        return CacheControl()

    delta_raw: dict[str, list[str | None]] = {name: [] for name in _DELTA_DIRECTIVES}
    flags: set[str] = set()

    for part in _split_directives(header):
        name, sep, value = part.partition("=")
        name = name.strip(_OWS).lower()
        if name in _DELTA_DIRECTIVES:
            delta_raw[name].append(value.strip(_OWS) if sep else None)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)

    values: dict[str, int | None] = {}
    malformed: set[str] = set()
    for name, raws in delta_raw.items():
        if not raws:
            values[name] = None
            continue
        if len(set(raws)) > 1:
            # Conflicting duplicates are invalid (RFC 9111, section 4.2.1).
            values[name] = None
            malformed.add(name)
            continue
        try:
            values[name] = parse_delta_seconds(raws[0])
        except ValueError:
            values[name] = None
            malformed.add(name)

    return CacheControl(
        max_age=values["max-age"],
        s_maxage=values["s-maxage"],
        stale_while_revalidate=values["stale-while-revalidate"],
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=frozenset(malformed),
    )


def current_age(age_header: str | None, response_time: float, now: float) -> float:
    """Return the current age in seconds (RFC 9111, section 4.2.3).

    A missing ``Age`` header counts as 0.  A malformed ``Age`` header is not
    trusted: it counts as ``MAX_DELTA_SECONDS``, so the response is stale
    unless its lifetime is also at the maximum.
    """
    if not _is_finite(response_time) or not _is_finite(now):
        raise ValueError("response_time and now must be finite numbers")
    if age_header is None:
        initial = 0
    else:
        try:
            initial = parse_delta_seconds(age_header)
        except ValueError:
            initial = MAX_DELTA_SECONDS
    resident = max(0.0, now - response_time)
    return initial + resident


def freshness_lifetime(response: CacheControl | str | None, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response."""
    cc = _as_cache_control(response)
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


def decide(
    request: CacheControl | str | None,
    response: CacheControl | str | None,
    *,
    shared: bool,
    age: float,
) -> str:
    """Return the cache action for a stored or candidate response.

    One of ``STORE_FRESH``, ``REVALIDATE``, ``SERVE_STALE`` or ``BYPASS``.
    ``age`` is the current age in seconds, as returned by ``current_age``.
    """
    if not _is_finite(age) or age < 0:
        raise ValueError("age must be a non-negative finite number")

    req = _as_cache_control(request)
    resp = _as_cache_control(response)

    if req.no_store or resp.no_store:
        return BYPASS
    if shared and resp.private:
        return BYPASS
    if req.no_cache or resp.no_cache:
        return REVALIDATE

    lifetime = freshness_lifetime(resp, shared=shared)
    if age < lifetime:
        return STORE_FRESH

    swr = 0
    if resp.stale_while_revalidate is not None and not resp.must_revalidate:
        swr = resp.stale_while_revalidate
    if swr > 0 and age - lifetime < swr:
        return SERVE_STALE
    return REVALIDATE


def _as_cache_control(value: CacheControl | str | None) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def _is_finite(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)
