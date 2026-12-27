"""RFC 9111 Cache-Control parsing and cache decision engine.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value.  Directive names are case-insensitive.
Delta-seconds directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
accept only ASCII digits, optionally wrapped in double quotes.  Values above
``2**31`` are clamped to ``2**31`` (RFC 9111 section 1.2.2).  A directive that
is missing its value, negative, non-numeric, or conflicts with a duplicate is
*malformed*: its ``seconds`` is ``None``.  A malformed age directive never
crashes the engine; it makes the response stale.

``decide`` returns one of four deterministic actions:

* ``store_fresh``  - the stored response is fresh and may be served.
* ``serve_stale``  - the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating.
* ``revalidate``   - the response must be validated with the origin first.
* ``bypass``       - the response must not be stored or served from cache.

In a shared cache, ``s-maxage`` overrides ``max-age``.  A malformed
``s-maxage`` does not fall back to ``max-age``; it gives zero freshness.  A
private cache ignores ``s-maxage`` entirely.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

MAX_DELTA_SECONDS = 2**31

_DIGITS_RE = re.compile(r"[0-9]+")

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-store",
    "no-cache",
    "private",
    "public",
    "immutable",
    "must-revalidate",
)

STORE_FRESH = "store_fresh"
SERVE_STALE = "serve_stale"
REVALIDATE = "revalidate"
BYPASS = "bypass"


@dataclass(frozen=True)
class AgeDirective:
    """A delta-seconds directive; ``seconds`` is ``None`` when malformed."""

    seconds: Optional[int]

    @property
    def malformed(self) -> bool:
        return self.seconds is None


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives."""

    no_store: bool = False
    no_cache: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    max_age: Optional[AgeDirective] = None
    s_maxage: Optional[AgeDirective] = None
    stale_while_revalidate: Optional[AgeDirective] = None
    unknown: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Result of :func:`decide`.

    ``current_age`` is ``None`` when the ``Age`` header was malformed.
    """

    action: str
    freshness_lifetime: int
    current_age: Optional[int]
    reason: str


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1]
    return value


def parse_delta_seconds(raw: Optional[str]) -> Optional[int]:
    """Return the clamped delta-seconds value, or ``None`` if malformed.

    Accepts only digits 0-9, optionally wrapped in double quotes.  Rejects
    missing, empty, negative, signed, fractional or non-ASCII values.
    """
    if raw is None:
        return None
    value = _unquote(raw)
    if not _DIGITS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are outside double-quoted strings."""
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


def _merge_age(
    existing: Optional[AgeDirective], new: AgeDirective
) -> AgeDirective:
    """Duplicate age directives must agree; disagreement is malformed."""
    if existing is None:
        return new
    if existing.seconds == new.seconds:
        return existing
    return AgeDirective(None)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value. Never raises on bad input."""
    if not header:
        return CacheControl()

    flags = {name: False for name in _FLAG_DIRECTIVES}
    ages: dict[str, Optional[AgeDirective]] = {name: None for name in _AGE_DIRECTIVES}
    unknown: list[str] = []

    for item in _split_directives(str(header)):
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _AGE_DIRECTIVES:
            seconds = parse_delta_seconds(value) if sep else None
            ages[name] = _merge_age(ages[name], AgeDirective(seconds))
        elif name in _FLAG_DIRECTIVES:
            # no-cache may carry a field list; the whole response is still
            # subject to revalidation, so the qualifier is ignored here.
            flags[name] = True
        else:
            unknown.append(name)

    return CacheControl(
        no_store=flags["no-store"],
        no_cache=flags["no-cache"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        must_revalidate=flags["must-revalidate"],
        max_age=ages["max-age"],
        s_maxage=ages["s-maxage"],
        stale_while_revalidate=ages["stale-while-revalidate"],
        unknown=tuple(unknown),
    )


def parse_age_header(raw: Optional[str]) -> Optional[int]:
    """Parse the ``Age`` header. ``None`` means absent or malformed."""
    return parse_delta_seconds(raw)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds from response directives.

    Heuristic freshness and ``Expires`` are out of scope, so a response with
    no usable age directive has lifetime 0.
    """
    if shared and response.s_maxage is not None:
        if response.s_maxage.malformed:
            return 0
        return response.s_maxage.seconds  # type: ignore[return-value]
    if response.max_age is not None:
        if response.max_age.malformed:
            return 0
        return response.max_age.seconds  # type: ignore[return-value]
    return 0


def current_age(
    age_header: Optional[str], *, stored_at: float, now: float
) -> Optional[int]:
    """Current age: ``Age`` header value plus time resident in the cache.

    Returns ``None`` when the ``Age`` header is malformed.  A missing header
    counts as 0.
    """
    if age_header is None or not str(age_header).strip():
        base = 0
    else:
        base = parse_age_header(age_header)
        if base is None:
            return None
    resident = max(0, int(now - stored_at))
    return min(base + resident, MAX_DELTA_SECONDS * 2)


def decide(
    *,
    request_cache_control: Optional[str],
    response_cache_control: Optional[str],
    shared: bool,
    stored_at: float,
    now: float,
    age_header: Optional[str] = None,
) -> CacheDecision:
    """Choose a deterministic cache action for a stored response.

    Precedence: ``no-store`` (request or response) and, in shared caches,
    ``private`` always yield ``bypass``.  Then ``no-cache`` forces
    ``revalidate``.  Then freshness decides ``store_fresh``.  A stale response
    is ``serve_stale`` only inside its ``stale-while-revalidate`` window, and
    never when ``must-revalidate`` is set.  Everything else revalidates.
    """
    req = parse_cache_control(request_cache_control)
    resp = parse_cache_control(response_cache_control)

    lifetime = freshness_lifetime(resp, shared=shared)
    age = current_age(age_header, stored_at=stored_at, now=now)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if req.no_store or resp.no_store:
        return result(BYPASS, "no-store")
    if shared and resp.private:
        return result(BYPASS, "private-in-shared-cache")
    if resp.no_cache or req.no_cache:
        return result(REVALIDATE, "no-cache")
    if age is None:
        return result(REVALIDATE, "malformed-age")

    # A request max-age caps the acceptable age. Malformed request max-age is
    # treated as 0 so that the client is never served older content by accident.
    request_limit: Optional[int] = None
    if req.max_age is not None:
        request_limit = 0 if req.max_age.malformed else req.max_age.seconds

    if age < lifetime and (request_limit is None or age <= request_limit):
        return result(STORE_FRESH, "fresh")

    if request_limit is not None and age > request_limit:
        return result(REVALIDATE, "request-max-age-exceeded")

    swr = resp.stale_while_revalidate
    if (
        swr is not None
        and not swr.malformed
        and not resp.must_revalidate
        and age - lifetime < swr.seconds  # type: ignore[operator]
    ):
        return result(SERVE_STALE, "stale-while-revalidate")

    return result(REVALIDATE, "stale")
