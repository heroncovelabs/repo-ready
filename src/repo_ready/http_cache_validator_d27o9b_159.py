"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` reads a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are case-insensitive. Integer
directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) accept only
plain decimal digits; negative, signed, fractional or otherwise malformed values
are rejected (stored as ``None``) and their names are listed in
``CacheControl.malformed``. Malformed input never raises.

``freshness_lifetime`` applies the shared-cache rule that ``s-maxage`` overrides
``max-age``. ``compute_current_age`` implements the RFC 9111 section 4.2.3 age
calculation. ``decide_action`` returns one of ``store_fresh``, ``revalidate``,
``serve_stale`` or ``bypass``. Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "CacheControl",
    "compute_current_age",
    "decide_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
# A directive is a run of characters that is either a quoted string or not a
# comma/quote, so commas inside quoted arguments do not split directives.
_DIRECTIVE_RE = re.compile(r'((?:"(?:[^"\\]|\\.)*"|[^,"])+)')
_AGE_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "must-revalidate", "immutable", "private", "public"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives. Integer fields are ``None`` when absent or malformed."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return ``value`` as a non-negative integer, or ``None`` if it is not plain digits."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if _DELTA_SECONDS_RE.fullmatch(text):
        return int(text)
    return None


def _split_directive(piece: str) -> tuple[str, Optional[str]]:
    name, sep, value = piece.partition("=")
    value = value.strip()
    if sep and len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    return name.strip().lower(), (value if sep else None)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value. ``None`` or non-string input yields defaults."""
    if not isinstance(header, str):
        return CacheControl()
    ages: dict[str, Optional[int]] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for piece in _DIRECTIVE_RE.findall(header):
        name, value = _split_directive(piece.strip())
        if name in _AGE_DIRECTIVES:
            parsed = parse_delta_seconds(value)
            if name not in ages:
                ages[name] = parsed
                if parsed is None and name not in malformed:
                    malformed.append(name)
            elif ages[name] != parsed:
                # Conflicting duplicates are invalid, so the directive is dropped.
                ages[name] = None
                if name not in malformed:
                    malformed.append(name)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds. ``s-maxage`` applies only to shared caches."""
    if shared and cc.s_maxage is not None:
        return cc.s_maxage
    if cc.max_age is not None:
        return cc.max_age
    return 0


def compute_current_age(
    *,
    age_header: Optional[str],
    date: Optional[float],
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    A malformed ``Age`` header is ignored and counted as 0. A missing ``date``
    contributes no apparent age. Negative intervals are clamped to 0.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    freshness: int,
    age: float,
) -> str:
    """Return the cache action for a request/response pair.

    Precedence: ``no-store`` on either side gives ``bypass``; a ``private``
    response in a shared cache gives ``bypass``; ``no-cache`` gives
    ``revalidate``; a request ``max-age`` the age has reached gives
    ``revalidate``; age below ``freshness`` gives ``store_fresh``; a stale
    response within ``stale-while-revalidate`` (and not ``must-revalidate``)
    gives ``serve_stale``; anything else gives ``revalidate``.
    """
    if request.no_store or response.no_store:
        return ACTION_BYPASS
    if shared and response.private:
        return ACTION_BYPASS
    if request.no_cache or response.no_cache:
        return ACTION_REVALIDATE
    if request.max_age is not None and age >= request.max_age:
        return ACTION_REVALIDATE
    if age < freshness:
        return ACTION_STORE_FRESH
    stale_for = age - freshness
    if (
        response.stale_while_revalidate is not None
        and not response.must_revalidate
        and stale_for <= response.stale_while_revalidate
    ):
        return ACTION_SERVE_STALE
    return ACTION_REVALIDATE
