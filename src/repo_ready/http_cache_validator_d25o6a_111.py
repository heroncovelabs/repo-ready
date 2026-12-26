"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

The module is pure and standard-library only.  It offers three layers:

* :func:`parse_cache_control` turns a ``Cache-Control`` header value into a
  :class:`CacheControl` record.  Directive names are case-insensitive.  Delta
  seconds (``max-age``, ``s-maxage``, ``stale-while-revalidate``) are validated
  strictly: a value is *malformed* when it is missing, negative, or contains
  anything other than the digits ``0``-``9`` (optionally wrapped in double
  quotes).  Malformed values never raise; they set a flag instead.  Values
  above :data:`MAX_DELTA_SECONDS` (2**31) are clamped to that bound, as RFC 9111
  section 1.2.2 requires.
* :func:`compute_freshness_lifetime` and :func:`compute_current_age` implement
  RFC 9111 sections 4.2.1 and 4.2.3.
* :func:`decide_cache_action` and :func:`evaluate_response` choose one of the
  deterministic actions in :data:`ACTIONS`:

  ``store_fresh``
      Store the response and serve it: it is still fresh.
  ``revalidate``
      Do not serve it without first validating with the origin.
  ``serve_stale``
      Serve the stale response while revalidating in the background; allowed
      only by ``stale-while-revalidate`` (RFC 5861) and never together with
      ``no-cache`` or ``must-revalidate``.
  ``bypass``
      Neither store nor serve from cache (``no-store``, or ``private`` in a
      shared cache).

Heuristic freshness (RFC 9111 section 4.2.2) is not implemented: a response
without ``max-age``/``s-maxage`` and without a valid ``Expires`` is treated as
having zero freshness lifetime, which is the conservative choice.
"""

from __future__ import annotations

import email.utils
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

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
    "compute_freshness_lifetime",
    "decide_cache_action",
    "evaluate_response",
    "parse_age_header",
    "parse_cache_control",
    "parse_http_date",
]

MAX_DELTA_SECONDS = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_DIGITS = re.compile(r"[0-9]+")
_DELTA_NAMES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_NAMES = ("no-cache", "no-store", "must-revalidate", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    A delta-seconds field is ``None`` when absent or malformed; the matching
    ``*_malformed`` flag distinguishes the two.  Conflicting duplicate
    occurrences of a delta-seconds directive count as malformed.
    """

    max_age: int | None = None
    max_age_malformed: bool = False
    s_maxage: int | None = None
    s_maxage_malformed: bool = False
    stale_while_revalidate: int | None = None
    stale_while_revalidate_malformed: bool = False
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    unknown: tuple[str, ...] = field(default_factory=tuple)


def _parse_delta_seconds(raw: str | None) -> int | None:
    """Return the clamped delta-seconds value, or ``None`` if malformed."""
    if raw is None:
        return None
    text = raw.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DELTA_DIGITS.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def _split_directives(value: str) -> list[tuple[str, str | None]]:
    """Split a header value on commas outside quoted strings.

    Returns ``(name, argument)`` pairs with names lowercased.  The argument is
    the raw text after ``=`` (quotes kept), or ``None`` for bare directives.
    """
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
            in_quotes = not in_quotes
            buf.append(ch)
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))

    directives: list[tuple[str, str | None]] = []
    for part in parts:
        item = part.strip()
        if not item:
            continue
        name, sep, arg = item.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        directives.append((name, arg.strip() if sep else None))
    return directives


def parse_cache_control(value: Any) -> CacheControl:
    """Parse a ``Cache-Control`` header value.  Never raises.

    ``None`` or a non-string value yields an empty :class:`CacheControl`.
    """
    if not isinstance(value, str):
        return CacheControl()

    delta_raw: dict[str, list[str | None]] = {name: [] for name in _DELTA_NAMES}
    flags = {name: False for name in _FLAG_NAMES}
    unknown: list[str] = []

    for name, arg in _split_directives(value):
        if name in delta_raw:
            delta_raw[name].append(arg)
        elif name in flags:
            # Field-qualified forms such as ``private="Set-Cookie"`` are
            # applied to the whole response: the conservative reading.
            flags[name] = True
        else:
            unknown.append(name)

    def resolve(name: str) -> tuple[int | None, bool]:
        occurrences = delta_raw[name]
        if not occurrences:
            return None, False
        values = [_parse_delta_seconds(arg) for arg in occurrences]
        if any(v is None for v in values) or len(set(values)) != 1:
            return None, True
        return values[0], False

    max_age, max_age_bad = resolve("max-age")
    s_maxage, s_maxage_bad = resolve("s-maxage")
    swr, swr_bad = resolve("stale-while-revalidate")

    return CacheControl(
        max_age=max_age,
        max_age_malformed=max_age_bad,
        s_maxage=s_maxage,
        s_maxage_malformed=s_maxage_bad,
        stale_while_revalidate=swr,
        stale_while_revalidate_malformed=swr_bad,
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        must_revalidate=flags["must-revalidate"],
        immutable=flags["immutable"],
        private=flags["private"],
        public=flags["public"],
        unknown=tuple(unknown),
    )


def parse_age_header(value: Any) -> int | None:
    """Parse an ``Age`` header.  Returns ``None`` when missing or malformed."""
    return _parse_delta_seconds(value if isinstance(value, str) else None)


def parse_http_date(value: Any) -> int | None:
    """Parse an HTTP-date into epoch seconds, or ``None`` if unparseable."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        return None
    try:
        return int(parsed.timestamp())
    except (OverflowError, OSError, ValueError):
        return None


def compute_freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: int | None = None,
    expires: int | None = None,
    expires_malformed: bool = False,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    In a shared cache ``s-maxage`` takes precedence over ``max-age``; a
    malformed ``s-maxage`` yields zero and does *not* fall back to ``max-age``.
    A private cache ignores ``s-maxage`` entirely.  A malformed ``max-age``
    yields zero.  Without either directive, ``Expires`` minus ``Date`` is used
    when both are valid; otherwise the lifetime is zero.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if response.s_maxage_malformed:
            return 0
    if response.max_age is not None:
        return response.max_age
    if response.max_age_malformed:
        return 0
    if expires_malformed or expires is None or date is None:
        return 0
    return max(0, min(expires - date, MAX_DELTA_SECONDS))


def compute_current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: int | None = None,
    age_value: int | None = 0,
) -> float:
    """Return the current age of a stored response (RFC 9111 section 4.2.3).

    ``age_value`` is the parsed ``Age`` header (``0`` if absent).  A missing or
    invalid ``Date`` falls back to ``response_time``.
    """
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of a cache decision."""

    action: str
    freshness_lifetime: int
    current_age: float | None
    reason: str


def decide_cache_action(
    response: CacheControl,
    *,
    shared: bool,
    freshness_lifetime: int,
    current_age: float | None,
    request: CacheControl | None = None,
) -> CacheDecision:
    """Choose the cache action for one response.

    Precedence, first match wins:

    1. ``no-store`` on the request or response -> ``bypass``.
    2. ``private`` response in a shared cache -> ``bypass``.
    3. ``no-cache`` on the request or response -> ``revalidate``.
    4. Unknown current age, or a request ``max-age`` the response does not
       meet, or a malformed request ``max-age`` -> ``revalidate``.
    5. Current age below freshness lifetime -> ``store_fresh``.
    6. Stale: ``serve_stale`` if ``stale-while-revalidate`` covers the
       overshoot and the response has no ``must-revalidate``; otherwise
       ``revalidate``.
    """
    lifetime = freshness_lifetime

    if (request is not None and request.no_store) or response.no_store:
        return CacheDecision(BYPASS, lifetime, current_age, "no-store")
    if shared and response.private:
        return CacheDecision(BYPASS, lifetime, current_age, "private response in shared cache")
    if response.no_cache or (request is not None and request.no_cache):
        return CacheDecision(REVALIDATE, lifetime, current_age, "no-cache")
    if current_age is None:
        return CacheDecision(REVALIDATE, lifetime, current_age, "age unknown")
    if request is not None and request.max_age_malformed:
        return CacheDecision(REVALIDATE, lifetime, current_age, "malformed request max-age")
    if request is not None and request.max_age is not None and current_age > request.max_age:
        return CacheDecision(REVALIDATE, lifetime, current_age, "request max-age exceeded")

    if current_age < lifetime:
        return CacheDecision(STORE_FRESH, lifetime, current_age, "fresh")

    overshoot = current_age - lifetime
    swr = response.stale_while_revalidate
    if swr is not None and not response.must_revalidate and overshoot < swr:
        return CacheDecision(SERVE_STALE, lifetime, current_age, "stale-while-revalidate")
    return CacheDecision(REVALIDATE, lifetime, current_age, "stale")


def evaluate_response(
    response_headers: Mapping[str, str],
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    request_headers: Mapping[str, str] | None = None,
) -> CacheDecision:
    """Evaluate a stored response from raw header mappings.

    Header names are matched case-insensitively.  Malformed ``Age``, ``Date``
    or ``Expires`` values are treated conservatively: an unknown age forces
    revalidation, and an unusable ``Expires`` gives zero lifetime.
    """
    resp = _lower_keys(response_headers)
    req = _lower_keys(request_headers) if request_headers is not None else None

    response_cc = parse_cache_control(resp.get("cache-control"))
    request_cc = parse_cache_control(req.get("cache-control")) if req is not None else None

    date = parse_http_date(resp.get("date"))
    expires_raw = resp.get("expires")
    expires = parse_http_date(expires_raw)
    expires_malformed = expires_raw is not None and expires is None

    age_raw = resp.get("age")
    age_value = parse_age_header(age_raw) if age_raw is not None else 0
    age_malformed = age_raw is not None and age_value is None

    lifetime = compute_freshness_lifetime(
        response_cc,
        shared=shared,
        date=date,
        expires=expires,
        expires_malformed=expires_malformed,
    )
    current_age: float | None
    if age_malformed:
        current_age = None
    else:
        current_age = compute_current_age(
            request_time=request_time,
            response_time=response_time,
            now=now,
            date=date,
            age_value=age_value,
        )
    return decide_cache_action(
        response_cc,
        shared=shared,
        freshness_lifetime=lifetime,
        current_age=current_age,
        request=request_cc,
    )


def _lower_keys(headers: Mapping[str, str] | None) -> dict[str, str]:
    if not headers:
        return {}
    return {str(k).strip().lower(): v for k, v in headers.items()}
