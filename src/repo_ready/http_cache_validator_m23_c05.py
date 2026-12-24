"""RFC 9111 Cache-Control parsing and cache freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into an immutable :class:`CacheControl`.  Directive names are matched
case-insensitively.  Delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) only accept plain decimal digits; anything else
(negative, fractional, empty, non-numeric, or conflicting duplicates) is
ignored and its name is recorded in ``CacheControl.malformed`` instead of
raising.

``freshness_lifetime`` and ``current_age`` implement the RFC 9111 section 4.2
arithmetic, and ``decide_action`` maps the result onto one of four
deterministic actions: ``store_fresh``, ``revalidate``, ``serve_stale`` or
``bypass``.  Shared caches honour ``s-maxage`` and refuse ``private``
responses; private caches ignore ``s-maxage`` and may store private responses.

Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "BYPASS",
    "CacheControl",
    "CacheDecision",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide_action",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DELTA_SECONDS = re.compile(r"[0-9]+")
_DELTA_NAMES = ("max-age", "s-maxage", "stale-while-revalidate")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``no-cache`` and ``private`` with field-name arguments are treated as the
    bare directive, which is the conservative reading.  ``None`` means the
    delta-seconds directive was absent or malformed.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: tuple[str, ...] = field(default_factory=tuple)


def parse_cache_control(value: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` or empty gives defaults."""
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError("Cache-Control value must be a str or None")

    delta: dict[str, Optional[int]] = {name: None for name in _DELTA_NAMES}
    seen: dict[str, int] = {}
    flags = {
        "no-cache": False,
        "no-store": False,
        "must-revalidate": False,
        "private": False,
        "public": False,
        "immutable": False,
    }
    malformed: list[str] = []

    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, arg = part.partition("=")
        name = name.strip().lower()
        arg = arg.strip()

        if name in delta:
            if not sep or not _DELTA_SECONDS.fullmatch(arg):
                malformed.append(name)
                continue
            number = int(arg)
            if name in seen and seen[name] != number:
                # Conflicting duplicates: ignore the directive entirely.
                malformed.append(name)
                delta[name] = None
                seen[name] = -1
                continue
            if seen.get(name) == -1:
                continue
            seen[name] = number
            delta[name] = number
        elif name in flags:
            flags[name] = True

    return CacheControl(
        max_age=delta["max-age"],
        s_maxage=delta["s-maxage"],
        stale_while_revalidate=delta["stale-while-revalidate"],
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        must_revalidate=flags["must-revalidate"],
        private=flags["private"],
        public=flags["public"],
        immutable=flags["immutable"],
        malformed=tuple(malformed),
    )


def parse_age(value: Optional[str]) -> Optional[int]:
    """Parse an ``Age`` header.  Returns ``None`` for absent or invalid values."""
    if value is None:
        return None
    text = value.strip()
    if not _DELTA_SECONDS.fullmatch(text):
        return None
    return int(text)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (0 when no explicit lifetime)."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    date: Optional[float] = None,
    age: Optional[int] = None,
) -> int:
    """Return the current age in seconds per RFC 9111 section 4.2.3.

    ``response_time`` is used as the request and response arrival time, so
    the response delay is taken as zero.  ``age`` is a parsed ``Age`` value;
    ``None`` counts as zero.  Clock skew that would make an interval negative
    is clamped to zero.
    """
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    corrected_initial_age = max(apparent_age, float(age or 0))
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


@dataclass(frozen=True)
class CacheDecision:
    action: str
    reason: str


def decide_action(
    response: CacheControl,
    *,
    age: int,
    shared: bool = True,
    request: Optional[CacheControl] = None,
) -> CacheDecision:
    """Decide what a cache does with a stored response of the given age.

    Precedence: ``no-store`` (request or response) bypasses the cache; a
    ``private`` response bypasses a shared cache; ``no-cache`` revalidates;
    a request ``max-age`` smaller than the age revalidates; a fresh response
    is served and stored; a stale response within ``stale-while-revalidate``
    is served stale unless ``must-revalidate`` is set; otherwise revalidate.
    """
    if age < 0:
        raise ValueError("age must be non-negative")
    if request is None:
        request = CacheControl()

    if request.no_store or response.no_store:
        return CacheDecision(BYPASS, "no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, "private-in-shared-cache")
    if request.no_cache or response.no_cache:
        return CacheDecision(REVALIDATE, "no-cache")
    if request.max_age is not None and age > request.max_age:
        return CacheDecision(REVALIDATE, "request-max-age")

    lifetime = freshness_lifetime(response, shared=shared)
    if age < lifetime:
        return CacheDecision(STORE_FRESH, "fresh")

    swr = response.stale_while_revalidate
    if (
        swr is not None
        and not response.must_revalidate
        and age - lifetime <= swr
    ):
        return CacheDecision(SERVE_STALE, "stale-while-revalidate")
    return CacheDecision(REVALIDATE, "stale")
