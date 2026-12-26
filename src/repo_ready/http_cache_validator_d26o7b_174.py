"""RFC 9111 Cache-Control parsing and cache freshness decisions.

Pure standard library.  The module offers:

* :func:`parse_cache_control` -- parse a request or response ``Cache-Control``
  header into a :class:`CacheControl`.  Directive names are case-insensitive.
  ``max-age``, ``s-maxage`` and ``stale-while-revalidate`` take a delta-seconds
  value.  A value above ``2**31`` counts as ``2**31`` (RFC 9111, 1.2.2).  A
  value is *malformed* when it is missing, negative, or holds anything other
  than the digits ``0``-``9``; quotes around the value are allowed.  Malformed
  values never raise; they are recorded in :attr:`CacheControl.malformed`.
  Conflicting repeated numeric directives are also treated as malformed.
* :func:`freshness_lifetime` -- the freshness lifetime of a response for a
  shared or a private cache.  In a shared cache ``s-maxage`` overrides
  ``max-age``; a malformed ``s-maxage`` does *not* fall back to ``max-age`` and
  gives a lifetime of 0.  A private cache ignores ``s-maxage`` entirely.
* :func:`current_age` -- the current age of a stored response (RFC 9111,
  4.2.3).  A malformed ``Age`` header is ignored and counts as 0.
* :func:`decide_cache_action` -- one of ``store_fresh``, ``revalidate``,
  ``serve_stale`` or ``bypass`` for a stored response.

Precedence in :func:`decide_cache_action`:

1. ``no-store`` on the request or the response gives ``bypass``.
2. In a shared cache a ``private`` response gives ``bypass``.
3. ``no-cache`` (request or response) or a request ``max-age`` that the
   response age exceeds, or a malformed request ``max-age``, gives
   ``revalidate``.
4. A response younger than its freshness lifetime gives ``store_fresh``.
5. A stale response whose staleness is within its ``stale-while-revalidate``
   window gives ``serve_stale``; anything else gives ``revalidate``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet, Optional

MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "private",
    "public",
    "immutable",
)
_DIGITS = frozenset("0123456789")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` are ``None`` when
    the directive is absent or malformed; use :attr:`malformed` to tell the two
    apart.  Boolean flags are ``True`` when the directive is present.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: FrozenSet[str] = field(default_factory=frozenset)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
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
    return value


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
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


def _parse_delta(raw: Optional[str]) -> Optional[int]:
    """Return the clamped delta-seconds value, or ``None`` if malformed."""
    if raw is None:
        return None
    value = _unquote(raw.strip()).strip()
    if not value or any(ch not in _DIGITS for ch in value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value.  Never raises on bad input."""
    if not header or not isinstance(header, str):
        return CacheControl()

    delta_values: dict[str, list[Optional[int]]] = {name: [] for name in _DELTA_DIRECTIVES}
    flags: dict[str, bool] = {name: False for name in _FLAG_DIRECTIVES}
    malformed: set[str] = set()

    for part in _split_directives(header):
        part = part.strip()
        if not part:
            continue
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if not sep:
                delta_values[name].append(None)
            else:
                delta_values[name].append(_parse_delta(raw_value))
        elif name in flags:
            # Boolean directives take no argument; a field-name list
            # (e.g. ``no-cache="Set-Cookie"``) still applies to the whole
            # response, which is the conservative reading.
            flags[name] = True

    resolved: dict[str, Optional[int]] = {}
    for name in _DELTA_DIRECTIVES:
        values = delta_values[name]
        if not values:
            resolved[name] = None
            continue
        distinct = set(values)
        if len(distinct) != 1 or None in distinct:
            malformed.add(name)
            resolved[name] = None
        else:
            resolved[name] = values[0]

    return CacheControl(
        max_age=resolved["max-age"],
        s_maxage=resolved["s-maxage"],
        stale_while_revalidate=resolved["stale-while-revalidate"],
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        malformed=frozenset(malformed),
    )


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a shared or private cache."""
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
    response_time: float,
    request_time: float,
    now: float,
    date: Optional[float] = None,
    age_header: Optional[str] = None,
) -> float:
    """Return the current age of a stored response (RFC 9111, 4.2.3).

    ``date`` is the ``Date`` header as epoch seconds, if known.  ``age_header``
    is the raw ``Age`` header value; a malformed one is ignored (counts as 0).
    """
    age_value = _parse_delta(age_header) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide_cache_action`."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def decide_cache_action(
    response_cache_control: Optional[str],
    *,
    shared: bool,
    now: float,
    request_time: float,
    response_time: float,
    date: Optional[float] = None,
    age_header: Optional[str] = None,
    request_cache_control: Optional[str] = None,
) -> CacheDecision:
    """Decide what a cache should do with a stored response.

    Returns a :class:`CacheDecision` whose ``action`` is one of
    ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.
    """
    resp = parse_cache_control(response_cache_control)
    req = parse_cache_control(request_cache_control)
    lifetime = freshness_lifetime(resp, shared=shared)
    age = current_age(
        response_time=response_time,
        request_time=request_time,
        now=now,
        date=date,
        age_header=age_header,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if req.no_store:
        return result(ACTION_BYPASS, "request no-store")
    if resp.no_store:
        return result(ACTION_BYPASS, "response no-store")
    if shared and resp.private:
        return result(ACTION_BYPASS, "private response in shared cache")

    if req.no_cache:
        return result(ACTION_REVALIDATE, "request no-cache")
    if resp.no_cache:
        return result(ACTION_REVALIDATE, "response no-cache")
    if "max-age" in req.malformed:
        return result(ACTION_REVALIDATE, "malformed request max-age")
    if req.max_age is not None and age > req.max_age:
        return result(ACTION_REVALIDATE, "request max-age exceeded")

    if age < lifetime:
        return result(ACTION_STORE_FRESH, "fresh")

    swr = resp.stale_while_revalidate or 0
    staleness = age - lifetime
    if swr > 0 and staleness <= swr:
        return result(ACTION_SERVE_STALE, "stale within stale-while-revalidate")
    return result(ACTION_REVALIDATE, "stale")
