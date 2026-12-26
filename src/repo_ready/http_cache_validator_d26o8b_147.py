"""Parse HTTP Cache-Control headers and decide cache actions per RFC 9111.

Pure standard library. The module offers three layers:

- ``parse_cache_control`` turns a request or response ``Cache-Control`` field
  value into a ``CacheControl`` record. Directive names are matched
  case-insensitively, quoted values are unquoted, and the first occurrence of
  a repeated directive wins. Delta-seconds values that are negative,
  non-integer or missing are never raised as errors: the directive is listed
  in ``CacheControl.malformed`` and its value stays ``None``.
- ``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections
  4.2.1 and 4.2.3 for shared and private caches.
- ``decide`` combines both into one deterministic action:
  ``bypass``, ``revalidate``, ``serve_stale`` or ``store_fresh``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are clamped.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"^[0-9]+$")
_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; unknown directives go to ``extensions``."""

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
    malformed: tuple[str, ...] = ()
    extensions: tuple[tuple[str, str | None], ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: object) -> int | None:
    """Return a non-negative integer for a delta-seconds value, else ``None``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _DELTA_SECONDS_RE.match(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted-string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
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
    return [part.strip() for part in parts if part.strip()]


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one Cache-Control field value, or several field lines, safely."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        try:
            header = ",".join(line for line in header if isinstance(line, str))
        except TypeError:
            return CacheControl()

    fields: dict[str, object] = {}
    malformed: list[str] = []
    extensions: list[tuple[str, str | None]] = []
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        value = _unquote(raw_value.strip()) if sep else None
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value)
            if seconds is None:
                malformed.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
        else:
            extensions.append((name, value))
    return CacheControl(
        **fields,  # type: ignore[arg-type]
        malformed=tuple(malformed),
        extensions=tuple(extensions),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``date`` and ``expires`` are the parsed Date/Expires header values as
    epoch seconds. Invalid freshness directives make the response stale (0).
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: object = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    An invalid ``Age`` header value is ignored, as section 5.1 recommends.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    lifetime: int,
    age: int,
) -> CacheDecision:
    """Choose the cache action for a stored response and an incoming request.

    Precedence: ``no-store`` on either side (or ``private`` in a shared
    cache) bypasses the cache; then fresh immutable responses are served;
    then ``no-cache`` forces revalidation; then freshness decides, with
    ``stale-while-revalidate`` allowing a stale response unless
    ``must-revalidate`` (or ``proxy-revalidate`` in a shared cache) applies.
    """

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")

    fresh = age < lifetime
    if fresh and response.immutable and not response.no_cache:
        return result(STORE_FRESH, "fresh immutable response")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if "max-age" in request.malformed:
        return result(REVALIDATE, "malformed request max-age")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    if response.must_revalidate or (shared and response.proxy_revalidate):
        return result(REVALIDATE, "stale and must revalidate")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
