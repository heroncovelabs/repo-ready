"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns one or more ``Cache-Control`` header values into
a :class:`CacheControl` record.  Directive names are matched case-insensitively.
Delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) accept only ASCII digits, optionally wrapped in
double quotes.  Values above :data:`MAX_DELTA_SECONDS` (2**31) are clamped to
that value.  A directive that is missing its value, negative, non-integer, or
conflicts with a duplicate is recorded in ``CacheControl.malformed`` instead of
raising.

``evaluate_cache_action`` chooses one of the actions in :data:`ACTIONS`:

* ``bypass``       - neither store nor serve from cache (``no-store`` on either
  side, or a ``private`` response in a shared cache).
* ``store_fresh``  - the response is fresh and may be stored and served.
* ``serve_stale``  - the response is stale but inside its
  ``stale-while-revalidate`` window.
* ``revalidate``   - the cached copy must be validated with the origin first.

Freshness lifetime follows RFC 9111 section 4.2.1 for the two cache kinds.  In a
shared cache ``s-maxage`` overrides ``max-age``, and a malformed ``s-maxage``
counts as zero lifetime; it does not fall back to ``max-age``.  A private cache
ignores ``s-maxage`` whether or not it is well formed.  Heuristic freshness is
not modelled, so a response with no usable lifetime is always stale.  A
malformed ``max-age`` or ``Age`` is treated the same way, as stale.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "evaluate_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

MAX_DELTA_SECONDS = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_NAMES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_NAMES = frozenset(
    {"no-cache", "no-store", "private", "public", "immutable"}
)
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Delta-seconds fields are ``None`` when absent or malformed; the name of a
    malformed directive is listed in ``malformed``.  ``directives`` keeps every
    (lowercase name, unquoted value or ``None``) pair in the order received.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: frozenset[str] = frozenset()
    directives: tuple[tuple[str, str | None], ...] = field(default=())


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`evaluate_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def parse_delta_seconds(raw: str | None) -> int | None:
    """Parse a delta-seconds value, returning ``None`` when it is malformed.

    Accepts ASCII digits only, optionally surrounded by double quotes and
    optional whitespace.  Values above :data:`MAX_DELTA_SECONDS` are clamped.
    """
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS_RE.fullmatch(value):
        return None
    stripped = value.lstrip("0")
    # Guard before int(): very long digit strings are clamped without conversion.
    if len(stripped) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(stripped or "0"), MAX_DELTA_SECONDS)


def _split_header(value: str) -> list[str]:
    """Split a header value on commas that are outside quoted strings."""
    parts: list[str] = []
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
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _unquote(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        inner = raw[1:-1]
        return re.sub(r"\\(.)", r"\1", inner)
    return raw


def _coerce_headers(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def parse_cache_control(value: str | Iterable[str] | None) -> CacheControl:
    """Parse one Cache-Control header value, or several header values.

    Never raises for malformed input; problems are reported in
    ``CacheControl.malformed``.
    """
    items: list[tuple[str, str | None, bool]] = []  # (name, raw value, has '=')
    for header in _coerce_headers(value):
        for element in _split_header(header):
            name, sep, raw_value = element.partition("=")
            name = name.strip().lower()
            if not name:
                continue
            if sep:
                items.append((name, raw_value.strip(), True))
            else:
                items.append((name, None, False))

    directives: list[tuple[str, str | None]] = []
    seen: dict[str, list[int | None]] = {}
    malformed: set[str] = set()
    flags: dict[str, bool] = {}

    for name, raw, has_eq in items:
        if name in _DELTA_NAMES:
            if not has_eq or raw is None:
                malformed.add(name)
                directives.append((name, None))
                continue
            directives.append((name, raw))
            seen.setdefault(name, []).append(parse_delta_seconds(raw))
        else:
            if name in _FLAG_NAMES:
                flags[name] = True
            directives.append((name, _unquote(raw) if raw is not None else None))

    resolved: dict[str, int | None] = {}
    for name, parsed_values in seen.items():
        if any(v is None for v in parsed_values) or len(set(parsed_values)) > 1:
            malformed.add(name)
            resolved[name] = None
        else:
            resolved[name] = parsed_values[0]

    return CacheControl(
        max_age=resolved.get("max-age"),
        s_maxage=resolved.get("s-maxage"),
        stale_while_revalidate=resolved.get("stale-while-revalidate"),
        no_cache=flags.get("no-cache", False),
        no_store=flags.get("no-store", False),
        private=flags.get("private", False),
        public=flags.get("public", False),
        immutable=flags.get("immutable", False),
        malformed=frozenset(malformed),
        directives=tuple(directives),
    )


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (0 when none is usable)."""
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


def _age_value(age: str | Iterable[str] | None) -> int | None:
    """Parse the ``Age`` header.  Returns ``None`` when absent or malformed."""
    if age is None:
        return None
    if isinstance(age, str):
        return parse_delta_seconds(age)
    values = [str(v).strip() for v in age]
    parsed = {parse_delta_seconds(v) for v in values}
    if len(parsed) != 1 or None in parsed:
        return None
    return parsed.pop()


def current_age(
    *,
    response_time: float,
    request_time: float,
    now: float,
    date: int | None = None,
    age: str | Iterable[str] | None = None,
) -> float:
    """Compute the current age per RFC 9111 section 4.2.3.

    ``date`` is the origin ``Date`` as epoch seconds; ``None`` means it is
    unknown and the apparent age is taken as zero.  A missing ``Age`` header
    counts as zero.  A malformed ``Age`` header counts as the maximum age, so
    the response is treated as stale.
    """
    if age is None:
        age_value = 0
    else:
        parsed = _age_value(age)
        age_value = MAX_DELTA_SECONDS if parsed is None else parsed
    apparent_age = 0.0 if date is None else max(0.0, response_time - date)
    corrected_age_value = age_value + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def evaluate_cache_action(
    *,
    response_cache_control: str | Iterable[str] | None,
    request_cache_control: str | Iterable[str] | None = None,
    shared: bool,
    response_time: float,
    request_time: float,
    now: float,
    date: int | None = None,
    age: str | Iterable[str] | None = None,
) -> CacheDecision:
    """Choose a cache action for a stored response.

    The decision order is: ``no-store`` (request or response) and, in a shared
    cache, ``private`` give ``bypass``; ``no-cache`` on either side and a
    request ``max-age`` the current age exceeds give ``revalidate``; a fresh
    response gives ``store_fresh``; a stale response inside its
    ``stale-while-revalidate`` window gives ``serve_stale``; anything else is
    ``revalidate``.
    """
    resp = parse_cache_control(response_cache_control)
    req = parse_cache_control(request_cache_control)
    lifetime = freshness_lifetime(resp, shared=shared)
    age_now = current_age(
        response_time=response_time,
        request_time=request_time,
        now=now,
        date=date,
        age=age,
    )

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age_now, reason)

    if req.no_store:
        return decide(BYPASS, "request no-store")
    if resp.no_store:
        return decide(BYPASS, "response no-store")
    if shared and resp.private:
        return decide(BYPASS, "private response in shared cache")
    if resp.no_cache:
        return decide(REVALIDATE, "response no-cache")
    if req.no_cache:
        return decide(REVALIDATE, "request no-cache")
    if "max-age" in req.malformed:
        return decide(REVALIDATE, "malformed request max-age")
    if req.max_age is not None and age_now > req.max_age:
        return decide(REVALIDATE, "request max-age exceeded")
    if age_now < lifetime:
        return decide(STORE_FRESH, "fresh")
    swr = resp.stale_while_revalidate
    if swr is not None and age_now - lifetime <= swr:
        return decide(SERVE_STALE, "stale within stale-while-revalidate")
    return decide(REVALIDATE, "stale")
