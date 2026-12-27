"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` field
value into a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted arguments are unquoted, and the first occurrence of
a repeated directive wins (RFC 9111 section 4.2.1).  Malformed delta-seconds
arguments (negative, fractional, non-numeric or missing) never raise; the
directive is recorded in ``CacheControl.invalid`` instead and treated
conservatively by the decision engine.

``compute_current_age`` implements the age calculation of section 4.2.3,
``freshness_lifetime`` the lifetime rules of section 4.2.1, and ``evaluate``
maps both onto one of four deterministic :class:`CacheAction` values for a
shared or private cache.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum

# RFC 9111 section 1.2.2: delta-seconds that overflow are treated as 2^31.
DELTA_SECONDS_MAX = 2**31

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_QUOTED_PAIR_RE = re.compile(r"\\(.)")


class CacheAction(str, Enum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_cache_fields: tuple[str, ...] = ()
    no_store: bool = False
    private: bool = False
    private_fields: tuple[str, ...] = ()
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds in *value*, or ``None`` when it is malformed."""
    if value is None or not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    if len(value.lstrip("0")) > len(str(DELTA_SECONDS_MAX)):
        return DELTA_SECONDS_MAX
    return min(int(value), DELTA_SECONDS_MAX)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; unknown directives are ignored."""
    delta: dict[str, int] = {}
    flags: set[str] = set()
    fields: dict[str, tuple[str, ...]] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for name, argument in _split_directives(header or ""):
        if name in seen:
            continue
        seen.add(name)
        if name in ("max-age", "s-maxage", "stale-while-revalidate"):
            seconds = parse_delta_seconds(argument)
            if seconds is None:
                invalid.append(name)
            else:
                delta[name] = seconds
        elif name in ("no-cache", "private"):
            flags.add(name)
            if argument:
                fields[name] = _field_names(argument)
        else:
            flags.add(name)
    return CacheControl(
        max_age=delta.get("max-age"),
        s_maxage=delta.get("s-maxage"),
        stale_while_revalidate=delta.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_cache_fields=fields.get("no-cache", ()),
        no_store="no-store" in flags,
        private="private" in flags,
        private_fields=fields.get("private", ()),
        public="public" in flags,
        immutable="immutable" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(sorted(invalid)),
    )


def compute_current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: str | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    Times are POSIX timestamps.  *age* is the raw ``Age`` field value; a
    malformed value is ignored.  A missing *date* means the origin's clock is
    assumed to agree with *response_time*.
    """
    age_value = parse_delta_seconds(age.strip() if age else None) or 0
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``.  Invalid freshness directives make the response stale, and
    without explicit freshness information the lifetime is zero.
    """
    if "max-age" in response.invalid or (shared and "s-maxage" in response.invalid):
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def evaluate(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    shared: bool,
    current_age: int,
    authorization: bool = False,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored *response* for *request*.

    Rules are applied in a fixed order so the result is deterministic:
    ``no-store`` always bypasses, then storage restrictions, then explicit
    revalidation demands, then freshness, then stale-serving allowances.
    """
    if current_age < 0:
        raise ValueError("current_age must be non-negative")
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def decide(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if response.no_store or request.no_store:
        return decide(CacheAction.BYPASS, "no-store")
    if shared and response.private and not response.private_fields:
        return decide(CacheAction.BYPASS, "private response in shared cache")
    if (
        shared
        and authorization
        and not (response.public or response.must_revalidate or response.s_maxage is not None)
    ):
        return decide(CacheAction.BYPASS, "authorized request in shared cache")
    if request.no_cache:
        return decide(CacheAction.REVALIDATE, "request no-cache")
    if response.no_cache and not response.no_cache_fields:
        return decide(CacheAction.REVALIDATE, "response no-cache")

    fresh = current_age < lifetime
    if fresh and response.immutable:
        return decide(CacheAction.STORE_FRESH, "immutable and fresh")
    if "max-age" in request.invalid or (
        request.max_age is not None and current_age > request.max_age
    ):
        return decide(CacheAction.REVALIDATE, "request max-age exceeded")
    if fresh:
        return decide(CacheAction.STORE_FRESH, "fresh")

    if response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    ):
        return decide(CacheAction.REVALIDATE, "stale and revalidation required")
    window = response.stale_while_revalidate
    if window is not None and current_age - lifetime <= window:
        return decide(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return decide(CacheAction.REVALIDATE, "stale")


def _split_directives(header: str) -> Iterator[tuple[str, str | None]]:
    parts: list[str] = []
    current: list[str] = []
    in_quotes = escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))

    for part in parts:
        name, separator, argument = part.partition("=")
        name = name.strip().lower()
        if name:
            yield name, _unquote(argument.strip()) if separator else None


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return _QUOTED_PAIR_RE.sub(r"\1", value[1:-1])
    return value


def _field_names(argument: str) -> tuple[str, ...]:
    return tuple(
        sorted({field.strip().lower() for field in argument.split(",") if field.strip()})
    )
