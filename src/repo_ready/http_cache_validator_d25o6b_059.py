"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are matched case-insensitively.
Delta-seconds directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be plain non-negative decimal integers; anything else (negative, fractional,
empty, non-numeric) is ignored and recorded in ``CacheControl.malformed`` rather
than raising.

``decide_cache_action`` returns one of the ``ACTION_*`` constants for a
request/response pair.  ``shared=True`` models a shared cache (which honours
``s-maxage`` and must not store ``private`` responses); ``shared=False`` models
a private cache.  All times are numeric seconds.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Optional, Union

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_SECONDS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.  Absent directives are ``None``/``False``."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple = field(default_factory=tuple)


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return ``value`` as a non-negative integer, or ``None`` if it is not one."""
    if value is None:
        return None
    text = value.strip()
    if not _DELTA_SECONDS.fullmatch(text):
        return None
    try:
        return int(text)
    except ValueError:  # absurdly long digit strings
        return None


def parse_cache_control(header: Union[str, Iterable[str], None]) -> CacheControl:
    """Parse a ``Cache-Control`` header value (or several header values)."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(str(part) for part in header)

    values: dict = {}
    flags: dict = {"no-cache": False, "no-store": False, "must-revalidate": False,
                   "immutable": False, "private": False, "public": False}
    malformed = []

    for raw in header.split(","):
        item = raw.strip()
        if not item:
            continue
        name, sep, arg = item.partition("=")
        name = name.strip().lower()
        arg = arg.strip()
        if name in ("max-age", "s-maxage", "stale-while-revalidate"):
            number = parse_delta_seconds(arg) if sep else None
            if number is None:
                malformed.append(name)
            elif name in values and values[name] != number:
                malformed.append(name)
                values.pop(name)
            else:
                values[name] = number
        elif name in flags:
            flags[name] = True
        else:
            # Unknown directives (including those with arguments) are ignored.
            continue

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        must_revalidate=flags["must-revalidate"],
        immutable=flags["immutable"],
        private=flags["private"],
        public=flags["public"],
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds; ``s-maxage`` overrides ``max-age`` for shared caches."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def compute_current_age(
    *,
    response_time: float,
    request_time: float,
    now: float,
    date: Optional[float] = None,
    age_header: Optional[str] = None,
) -> float:
    """Current age per RFC 9111 section 4.2.3.

    ``age_header`` is the raw ``Age`` value; malformed values count as zero.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0.0, corrected_initial_age + resident_time)


def decide_cache_action(
    request: Union[str, CacheControl, None],
    response: Union[str, CacheControl, None],
    *,
    current_age: float,
    shared: bool,
) -> str:
    """Return the cache action for a request/response pair at ``current_age``."""
    req = request if isinstance(request, CacheControl) else parse_cache_control(request)
    res = response if isinstance(response, CacheControl) else parse_cache_control(response)

    if req.no_store or res.no_store:
        return ACTION_BYPASS
    if shared and res.private:
        return ACTION_BYPASS
    if req.no_cache or res.no_cache:
        return ACTION_REVALIDATE
    if req.max_age is not None and current_age > req.max_age:
        return ACTION_REVALIDATE

    lifetime = freshness_lifetime(res, shared=shared)
    if current_age < lifetime:
        return ACTION_STORE_FRESH

    staleness = current_age - lifetime
    swr = res.stale_while_revalidate
    if not res.must_revalidate and swr is not None and staleness <= swr:
        return ACTION_SERVE_STALE
    return ACTION_REVALIDATE
