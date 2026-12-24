"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record.  Directive names are matched
case-insensitively, quoted arguments may contain commas, and the first
occurrence of a repeated directive wins (RFC 9111 section 4.2.1).

Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; quoted forms are
accepted and values are capped at 2**31 (section 1.2.2).  Negative,
non-integer or missing values never raise: the directive name is recorded in
``CacheControl.malformed`` and its value stays ``None``.  A malformed
freshness directive makes the response stale, so it errs towards
revalidation.

``compute_current_age`` implements the age calculation of section 4.2.3 and
``decide`` folds everything into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response seen
  by a shared cache;
- ``revalidate``: ``no-cache`` (a fresh ``immutable`` response ignores the
  request form), a request ``max-age`` the response is older than, or a
  stale response that may not be served stale;
- ``store_fresh``: the response is fresh;
- ``serve_stale``: the response is stale but still inside its
  ``stale-while-revalidate`` window (RFC 5861).

Field-qualified ``private="..."`` and ``no-cache="..."`` are handled
conservatively, exactly like their unqualified forms.  Only the Python
standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: oversized delta-seconds are clamped to 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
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
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds fields are ``None`` when absent or malformed; the names of
    malformed directives are listed in ``malformed``.
    """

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


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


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


def _parse_delta(raw: str | None) -> int | None:
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one header value, or several field lines, into directives.

    Unknown directives are ignored; malformed ones never raise.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)

    flags: dict[str, bool] = {}
    deltas: dict[str, int | None] = {}
    malformed: list[str] = []
    for directive in _split_directives(header):
        name, sep, raw = directive.partition("=")
        name = name.strip().lower()
        if name in _FLAG_DIRECTIVES:
            flags[name] = True
        elif name in _DELTA_DIRECTIVES and name not in deltas:
            value = _parse_delta(raw if sep else None)
            deltas[name] = value
            if value is None:
                malformed.append(name)

    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache=flags.get("no-cache", False),
        no_store=flags.get("no-store", False),
        immutable=flags.get("immutable", False),
        private=flags.get("private", False),
        public=flags.get("public", False),
        must_revalidate=flags.get("must-revalidate", False),
        proxy_revalidate=flags.get("proxy-revalidate", False),
        malformed=tuple(malformed),
    )


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header; ``None`` when absent or malformed."""
    return _parse_delta(value)


def freshness_lifetime(response: CacheControl, *, shared: bool = False) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``.  A malformed
    directive at the winning position, or no explicit lifetime at all,
    yields 0 (stale).
    """
    candidates = ("s-maxage", "max-age") if shared else ("max-age",)
    values = {"s-maxage": response.s_maxage, "max-age": response.max_age}
    for name in candidates:
        if name in response.malformed:
            return 0
        if values[name] is not None:
            return values[name]
    return 0


def _check_seconds(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


def compute_current_age(
    *,
    age_value: int,
    date_value: int,
    request_time: int,
    response_time: int,
    now: int,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    All times are integer epoch seconds; ``age_value`` is the parsed ``Age``
    header (0 when absent).
    """
    for field, value in (
        ("age_value", age_value),
        ("date_value", date_value),
        ("request_time", request_time),
        ("response_time", response_time),
        ("now", now),
    ):
        _check_seconds(value, field)
    if not request_time <= response_time <= now:
        raise ValueError("expected request_time <= response_time <= now")

    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def _may_serve_stale(response: CacheControl, shared: bool) -> bool:
    if response.must_revalidate:
        return False
    # s-maxage implies proxy-revalidate for shared caches (section 5.2.2.10).
    return not (shared and (response.proxy_revalidate or response.s_maxage is not None))


def decide(
    response: CacheControl | str | None,
    current_age: int,
    *,
    request: CacheControl | str | None = None,
    shared: bool = False,
) -> CacheDecision:
    """Decide what a private (default) or shared cache does with a response."""
    if not isinstance(response, CacheControl):
        response = parse_cache_control(response)
    if not isinstance(request, CacheControl):
        request = parse_cache_control(request)
    current_age = _check_seconds(current_age, "current_age")

    lifetime = freshness_lifetime(response, shared=shared)
    fresh = lifetime > current_age

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if response.no_store:
        return result(BYPASS, "response no-store")
    if request.no_store:
        return result(BYPASS, "request no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache")
    if "max-age" in request.malformed:
        return result(REVALIDATE, "malformed request max-age")
    if request.max_age is not None and current_age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate
    if swr is not None and current_age - lifetime <= swr and _may_serve_stale(response, shared):
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
