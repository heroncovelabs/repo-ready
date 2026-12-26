"""RFC 9111 ``Cache-Control`` parser and freshness/revalidation decision engine.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into an immutable :class:`CacheControl`.  Directive names are matched
case-insensitively.  Numeric directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integer delta-seconds; any
malformed or conflicting value is dropped to ``None`` and recorded in
``CacheControl.malformed`` instead of raising.  Malformed values therefore
never grant freshness.

``freshness_lifetime`` picks the lifetime for shared (``s-maxage`` wins over
``max-age``) or private caches, ``compute_current_age`` implements the RFC 9111
section 4.2.3 age calculation, and ``decide_cache_action`` /
``evaluate_cache`` return one of :data:`STORE_FRESH`, :data:`REVALIDATE`,
:data:`SERVE_STALE` or :data:`BYPASS`.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Tuple

__all__ = [
    "BYPASS",
    "CacheControl",
    "CacheEvaluation",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "compute_current_age",
    "decide_cache_action",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than 2**31 are clamped.
MAX_DELTA_SECONDS = 2147483648

_DELTA_RE = re.compile(r"[0-9]+")
_NUMERIC_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "private",
    "public",
    "immutable",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.  Absent numeric directives are ``None``."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: Tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class CacheEvaluation:
    """Result of :func:`evaluate_cache`: the chosen action plus the numbers used."""

    action: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return ``value`` as a non-negative integer, or ``None`` if it is not one.

    Only ASCII digits are accepted, so signs, decimals, spaces inside the
    number, empty strings and non-ASCII digits all yield ``None``.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _DELTA_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(value: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value.  ``None`` yields no directives.

    Raises :class:`TypeError` only when ``value`` is neither ``None`` nor a
    string.  Unknown directives are ignored.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError("Cache-Control value must be a str or None")

    numbers: dict = {}
    flags = set()
    malformed = []
    for raw in value.split(","):
        token = raw.strip()
        if not token:
            continue
        name, has_arg, arg = token.partition("=")
        name = name.strip().lower()
        arg = arg.strip()
        if len(arg) >= 2 and arg[0] == arg[-1] == '"':
            arg = arg[1:-1]

        if name in _NUMERIC_DIRECTIVES:
            number = parse_delta_seconds(arg) if has_arg else None
            if number is None:
                malformed.append(token)
            if name in numbers and numbers[name] != number:
                # Conflicting duplicates (or a bad value next to a good one).
                numbers[name] = None
                malformed.append(token)
            else:
                numbers[name] = number
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)

    return CacheControl(
        max_age=numbers.get("max-age"),
        s_maxage=numbers.get("s-maxage"),
        stale_while_revalidate=numbers.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds.

    A shared cache uses ``s-maxage`` when present, otherwise ``max-age``.  A
    private cache ignores ``s-maxage``.  With no usable directive the lifetime
    is ``0``, so the response is stale at once.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def compute_current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: Optional[int] = None,
    age: Optional[int] = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``date``, ``age`` and the times are epoch seconds or delta-seconds, with
    ``None`` meaning the header was absent.  Negative intervals caused by clock
    skew are clamped to zero.
    """
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    lifetime: int,
    age: int,
) -> str:
    """Return the cache action for a stored or incoming response.

    Rules, in order:

    1. ``no-store`` on either side means :data:`BYPASS`.
    2. A ``private`` response is :data:`BYPASS` for a shared cache.
    3. ``no-cache`` on either side means :data:`REVALIDATE`.
    4. A request ``max-age`` below the current age means :data:`REVALIDATE`.
    5. A response younger than its lifetime is :data:`STORE_FRESH`.
    6. A stale response within ``stale-while-revalidate`` is
       :data:`SERVE_STALE`, unless ``must-revalidate`` forbids it.
    7. Anything else is :data:`REVALIDATE`.
    """
    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE
    if request.max_age is not None and age > request.max_age:
        return REVALIDATE
    if age < lifetime:
        return STORE_FRESH
    swr = response.stale_while_revalidate
    if swr and not response.must_revalidate and age - lifetime <= swr:
        return SERVE_STALE
    return REVALIDATE


def evaluate_cache(
    request_header: Optional[str],
    response_header: Optional[str],
    *,
    shared: bool,
    request_time: int,
    response_time: int,
    now: int,
    date: Optional[int] = None,
    age_header: Optional[str] = None,
) -> CacheEvaluation:
    """Parse both headers, then return the action with its lifetime and age.

    A malformed ``Age`` header is treated as absent.
    """
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared)
    age = compute_current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=parse_delta_seconds(age_header),
    )
    action = decide_cache_action(
        request, response, shared=shared, lifetime=lifetime, age=age
    )
    return CacheEvaluation(action=action, freshness_lifetime=lifetime, current_age=age)
