"""Parse HTTP ``Cache-Control`` headers and decide how a cache may reuse a response.

Implements the parts of RFC 9111 (plus ``immutable`` from RFC 8246 and
``stale-while-revalidate`` from RFC 5861) needed to answer one question for a
stored response: may it be served as-is, served stale while revalidating in
the background, must it be revalidated, or must the cache be bypassed?

Parsing never raises.  Directive names are matched case-insensitively; when a
directive repeats, its first occurrence wins (RFC 9111 §4.2.1).  Age-valued
directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
non-negative integers; anything else is recorded in
:attr:`CacheControl.invalid` and its value is left as ``None``.  Values beyond
2**31 are clamped to 2**31 (RFC 9111 §1.2.2).

Decisions are conservative: a malformed freshness directive or ``Age`` header
makes the stored response stale (RFC 9111 §4.2.1), and field-qualified
``private="..."`` / ``no-cache="..."`` apply to the whole response, which RFC
9111 §5.2.2.4 and §5.2.2.7 explicitly allow.  All times are integer seconds
since the epoch.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "immutable",
        "private",
        "public",
        "must-revalidate",
        "proxy-revalidate",
    }
)
# One comma-separated list member, keeping commas inside quoted strings.
_MEMBER_RE = re.compile(r'(?:"(?:[^"\\]|\\.)*"|[^,"]|")+')
_DELTA_SECONDS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to freshness decisions."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class StoredResponse:
    """A response held by the cache, with the times needed to compute its age.

    ``age`` is the raw ``Age`` header value, ``date`` and ``expires`` the
    already-parsed ``Date`` and ``Expires`` header values.
    """

    cache_control: str | None
    request_time: int
    response_time: int
    date: int | None = None
    expires: int | None = None
    age: str | None = None


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the inputs that led to it.

    ``freshness_lifetime`` is ``None`` when the response carries malformed
    freshness information; ``current_age`` is ``None`` when its ``Age`` header
    is malformed.
    """

    action: str
    freshness_lifetime: int | None
    current_age: int | None
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return *value* as non-negative delta-seconds, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    ages: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    for member in _MEMBER_RE.findall(header or ""):
        name, has_value, raw_value = member.partition("=")
        name = name.strip().lower()
        if not name or name in ages or name in flags:
            continue
        if name in _AGE_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value if has_value else None)
            ages[name] = seconds
            if seconds is None:
                invalid.add(name)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=frozenset(invalid),
    )


def freshness_lifetime(
    cc: CacheControl,
    *,
    shared: bool,
    date: int | None = None,
    expires: int | None = None,
) -> int | None:
    """Return the freshness lifetime in seconds (RFC 9111 §4.2.1).

    ``s-maxage`` overrides ``max-age`` in shared caches, which in turn
    overrides ``Expires``.  Returns ``None`` when the governing directive is
    malformed and ``0`` when there is no explicit freshness information.
    """
    if shared and (cc.s_maxage is not None or "s-maxage" in cc.invalid):
        return cc.s_maxage
    if cc.max_age is not None or "max-age" in cc.invalid:
        return cc.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    age_value: int,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 §4.2.3)."""
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request_cache_control: str | None,
    response: StoredResponse,
    *,
    now: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a shared or private cache may satisfy a request."""
    request = parse_cache_control(request_cache_control)
    cc = parse_cache_control(response.cache_control)
    lifetime = freshness_lifetime(
        cc, shared=shared, date=response.date, expires=response.expires
    )
    age_value = parse_delta_seconds(response.age) if response.age is not None else 0
    age = None
    if age_value is not None:
        age = current_age(
            age_value=age_value,
            request_time=response.request_time,
            response_time=response.response_time,
            now=now,
            date=response.date,
        )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or cc.no_store:
        return result(BYPASS, "no-store")
    if shared and cc.private:
        return result(BYPASS, "private response in shared cache")
    if cc.no_cache:
        return result(REVALIDATE, "response no-cache")
    if lifetime is None:
        return result(REVALIDATE, "malformed freshness directive")
    if age is None:
        return result(REVALIDATE, "malformed Age header")

    if age < lifetime:
        too_old = request.max_age is not None and age > request.max_age
        if (request.no_cache or too_old) and not cc.immutable:
            return result(REVALIDATE, "request requires validation")
        return result(STORE_FRESH, "fresh")

    revalidation_required = cc.must_revalidate or (
        shared and (cc.proxy_revalidate or cc.s_maxage is not None)
    )
    swr = cc.stale_while_revalidate or 0
    if (
        not request.no_cache
        and not revalidation_required
        and age < lifetime + swr
    ):
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
