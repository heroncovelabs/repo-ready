"""RFC 9111 ``Cache-Control`` parser and freshness/revalidation decisions.

Public entry points:

* :func:`parse_cache_control` turns one or more ``Cache-Control`` field values
  into a :class:`CacheControl`.  Directive names are matched case-insensitively.
  Delta-second directives (``max-age``, ``s-maxage``,
  ``stale-while-revalidate``) must hold only the digits 0-9, optionally in
  quotes.  Values above :data:`MAX_DELTA_SECONDS` (2**31) are clamped to it.
  Missing, negative, non-digit or conflicting duplicate values are recorded in
  :attr:`CacheControl.malformed` and never raise.
* :func:`freshness_lifetime` computes the freshness lifetime (RFC 9111 4.2.1).
  In a shared cache ``s-maxage`` takes precedence over ``max-age``; a malformed
  ``s-maxage`` does not fall back to ``max-age``.  A private cache ignores
  ``s-maxage`` entirely.
* :func:`current_age` computes the current age (RFC 9111 4.2.3).
* :func:`decide` maps request/response directives and ages onto one of the
  deterministic actions in :data:`ACTIONS`.
* :func:`evaluate` runs the whole pipeline on raw header mappings.

Only the standard library is used.  Nothing here performs I/O.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Union

__all__ = [
    "ACTIONS",
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "evaluate",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
    "parse_http_date",
]

MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"
ACTIONS = (ACTION_STORE_FRESH, ACTION_REVALIDATE, ACTION_SERVE_STALE, ACTION_BYPASS)

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_BOOLEAN_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "private", "public", "must-revalidate", "immutable"}
)
_DIGITS = re.compile(r"[0-9]+")

HeaderValue = Union[str, Iterable[str], None]
Headers = Mapping[str, HeaderValue]


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-second fields are ``None`` when absent *or* malformed; use
    :attr:`malformed` to tell the two apart.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    malformed: frozenset[str] = field(default_factory=frozenset)
    present: frozenset[str] = field(default_factory=frozenset)
    """Names of delta-second directives that appeared, valid or not."""


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`evaluate` or :func:`decide`."""

    action: str
    reason: str
    freshness_lifetime: int = 0
    current_age: float = 0.0


def _split_directives(text: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quote = False
    escaped = False
    for ch in text:
        if in_quote:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quote = False
        elif ch == '"':
            in_quote = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        return re.sub(r"\\(.)", r"\1", inner)
    return value


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse a delta-seconds value such as ``60`` or ``"60"``.

    Returns ``None`` for missing, negative, empty or non-digit input.  Values
    larger than :data:`MAX_DELTA_SECONDS` are clamped to it.
    """
    if value is None:
        return None
    text = _unquote(value.strip())
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _normalize_field_values(value: HeaderValue) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return ",".join(str(v) for v in value)


def parse_cache_control(value: HeaderValue) -> CacheControl:
    """Parse one or more ``Cache-Control`` field values.

    ``value`` may be a single string, a list of field lines, or ``None``.
    Never raises on malformed input.
    """
    text = _normalize_field_values(value)
    seen: dict[str, list[str]] = {}
    booleans: dict[str, bool] = {}
    malformed: set[str] = set()

    for raw in _split_directives(text):
        raw = raw.strip()
        if not raw:
            continue
        name, sep, arg = raw.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _DELTA_DIRECTIVES:
            seen.setdefault(name, []).append(arg.strip() if sep else "")
        elif name in _BOOLEAN_DIRECTIVES:
            # Field-name arguments (e.g. no-cache="Set-Cookie") still mean the
            # directive is present; the field list itself is not interpreted.
            booleans[name] = True
        # Unknown extension directives are ignored.

    numbers: dict[str, int | None] = {}
    for name, args in seen.items():
        parsed = {parse_delta_seconds(a) for a in args}
        if len(parsed) != 1 or None in parsed:
            # Missing, negative, non-digit, or conflicting duplicates.
            malformed.add(name)
            numbers[name] = None
        else:
            numbers[name] = parsed.pop()

    return CacheControl(
        max_age=numbers.get("max-age"),
        s_maxage=numbers.get("s-maxage"),
        stale_while_revalidate=numbers.get("stale-while-revalidate"),
        no_cache=booleans.get("no-cache", False),
        no_store=booleans.get("no-store", False),
        private=booleans.get("private", False),
        public=booleans.get("public", False),
        must_revalidate=booleans.get("must-revalidate", False),
        immutable=booleans.get("immutable", False),
        malformed=frozenset(malformed),
        present=frozenset(seen),
    )


def parse_http_date(value: str | None) -> float | None:
    """Parse an HTTP-date into epoch seconds; ``None`` if absent or invalid."""
    if value is None or not value.strip():
        return None
    try:
        parsed = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None:
        return None
    return parsed.timestamp()


def freshness_lifetime(
    cache_control: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in whole seconds (RFC 9111 4.2.1).

    Precedence for a shared cache: ``s-maxage`` (valid or malformed), then
    ``max-age``, then ``Expires`` minus ``Date``.  A private cache skips
    ``s-maxage``.  A malformed directive yields lifetime 0 and does not fall
    back to a lower-precedence source.  ``expires`` is the parsed ``Expires``
    value, with an invalid ``Expires`` already mapped to a past time by the
    caller (see :func:`evaluate`).
    """
    names = cache_control.present
    if shared and "s-maxage" in names:
        if "s-maxage" in cache_control.malformed:
            return 0
        return cache_control.s_maxage or 0
    if "max-age" in names:
        if "max-age" in cache_control.malformed:
            return 0
        return cache_control.max_age or 0
    if expires is not None:
        base = date if date is not None else expires
        return max(0, int(expires - base))
    return 0


def current_age(
    *,
    age_value: int | None,
    date: float | None,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Return the current age in seconds (RFC 9111 4.2.3).

    ``age_value`` is the parsed ``Age`` header (``None`` if absent).  A missing
    ``Date`` is replaced by ``response_time``.
    """
    date_value = date if date is not None else response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    freshness: int,
    age: float,
) -> CacheDecision:
    """Choose a cache action for a stored or incoming response.

    Order of checks (first match wins):

    1. ``no-store`` on either side, or ``private`` in a shared cache: bypass.
    2. ``no-cache`` on the response or request: revalidate.
    3. A request ``max-age`` that the current age exceeds: revalidate.
       A malformed request ``max-age`` is treated as ``0``.
    4. Current age below freshness lifetime: store_fresh.
    5. Stale, but within ``stale-while-revalidate`` of the response: serve_stale.
    6. Otherwise: revalidate.
    """
    if request.no_store:
        return CacheDecision(ACTION_BYPASS, "request no-store", freshness, age)
    if response.no_store:
        return CacheDecision(ACTION_BYPASS, "response no-store", freshness, age)
    if shared and response.private:
        return CacheDecision(ACTION_BYPASS, "private response in shared cache", freshness, age)
    if response.no_cache:
        return CacheDecision(ACTION_REVALIDATE, "response no-cache", freshness, age)
    if request.no_cache:
        return CacheDecision(ACTION_REVALIDATE, "request no-cache", freshness, age)
    if "max-age" in request.malformed:
        req_max_age: int | None = 0
    else:
        req_max_age = request.max_age
    if req_max_age is not None and age > req_max_age:
        return CacheDecision(ACTION_REVALIDATE, "request max-age exceeded", freshness, age)
    if age < freshness:
        return CacheDecision(ACTION_STORE_FRESH, "fresh", freshness, age)
    overshoot = age - freshness
    swr = response.stale_while_revalidate or 0
    if swr > 0 and overshoot <= swr:
        return CacheDecision(ACTION_SERVE_STALE, "stale-while-revalidate window", freshness, age)
    return CacheDecision(ACTION_REVALIDATE, "stale", freshness, age)


def _lookup(headers: Headers, name: str) -> HeaderValue:
    """Case-insensitive header lookup; repeated field lines are combined."""
    values: list[str] = []
    found = False
    for key, value in headers.items():
        if key.lower() != name:
            continue
        found = True
        if value is None:
            continue
        if isinstance(value, str):
            values.append(value)
        else:
            values.extend(str(v) for v in value)
    if not found:
        return None
    return values


def evaluate(
    *,
    request_headers: Headers,
    response_headers: Headers,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
) -> CacheDecision:
    """Run the full pipeline on raw header mappings.

    Malformed ``Age`` is treated as the maximum age so the response is not
    trusted as fresh.  A malformed or missing ``Expires`` is a time in the
    past (epoch), so it yields zero lifetime.
    """
    req_cc = parse_cache_control(_lookup(request_headers, "cache-control"))
    res_cc = parse_cache_control(_lookup(response_headers, "cache-control"))

    # Per RFC 9111 4.2.2/4.2.3, a missing or invalid Date is taken to be the
    # time the response was received.
    date = parse_http_date(_first(response_headers, "date"))
    if date is None:
        date = response_time
    expires_raw = _first(response_headers, "expires")
    expires: float | None = None
    if expires_raw is not None:
        expires = parse_http_date(expires_raw)
        if expires is None:
            expires = 0.0  # invalid Expires is treated as already expired
    age_raw = _first(response_headers, "age")
    if age_raw is None:
        age_value: int | None = None
    else:
        age_value = parse_delta_seconds(age_raw)
        if age_value is None:
            age_value = MAX_DELTA_SECONDS

    lifetime = freshness_lifetime(res_cc, shared=shared, date=date, expires=expires)
    age = current_age(
        age_value=age_value,
        date=date,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )
    return decide(req_cc, res_cc, shared=shared, freshness=lifetime, age=age)


def _first(headers: Headers, name: str) -> str | None:
    values = _lookup(headers, name)
    if not values:
        return None
    return values[0] if isinstance(values, list) else str(values)
