"""Parse HTTP Cache-Control headers and decide how a cache may use a response.

:func:`parse_cache_control` parses a request or response ``Cache-Control``
header, :func:`freshness_lifetime` and :func:`current_age` implement the
calculations of RFC 9111 sections 4.2.1 and 4.2.3, and
:func:`evaluate_cache` combines them into a :class:`CacheDecision` with one of
these actions:

- ``bypass``: the response must not be stored or reused by this cache;
- ``revalidate``: the response must be validated with the origin before use;
- ``store_fresh``: the response is fresh and may be stored and served as is;
- ``serve_stale``: the response is stale but may still be served, because of
  ``stale-while-revalidate`` (RFC 5861) or the request's ``max-stale``.

Malformed input never raises. Ages must be non-negative decimal integers;
anything else is rejected and listed in :attr:`CacheControl.malformed`. A
response whose applicable ``max-age`` or ``s-maxage`` is malformed is treated
as stale, and a malformed ``Age`` header is ignored.

Choices made where the RFC leaves room:

- the first of several duplicate directives wins, unless any is malformed;
- the qualified forms ``no-cache="field"`` and ``private="field"`` restrict
  the whole response, like the unqualified forms;
- no heuristic freshness is used: without explicit freshness information a
  response is revalidated;
- an applicable ``s-maxage`` implies ``proxy-revalidate`` (section 5.2.2.10),
  so a shared cache never serves such a response stale;
- a request ``max-age=0`` always revalidates, except for a fresh ``immutable``
  response (RFC 8246).

Request method, status code and ``Vary`` matching are left to the caller. The
clock is always passed in, so results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# Larger values are clamped to this one, as RFC 9111 section 1.2.2 requires.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh"}
)
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "immutable", "private", "public", "must-revalidate", "proxy-revalidate"}
)

_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
# A list member: commas inside a terminated quoted string do not separate, while
# an unterminated quote is an ordinary character and cannot hide later members.
_MEMBER = re.compile(r'(?:"(?:[^"\\]|\\.)*"|[^,])+', re.DOTALL)

HeaderValue = str | Iterable[str]


@dataclass(frozen=True)
class CacheControl:
    """Directives of a request or response ``Cache-Control`` header.

    Ages are ``None`` when absent or malformed. A ``max-stale`` without a value
    accepts any staleness and is stored as :data:`MAX_DELTA_SECONDS`.
    ``malformed`` holds the sorted names of rejected directives and
    ``extensions`` the sorted ``(name, value)`` pairs of unrecognised ones.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    no_cache_fields: tuple[str, ...] = ()
    private_fields: tuple[str, ...] = ()
    extensions: tuple[tuple[str, str | None], ...] = ()
    malformed: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take and why.

    ``freshness_lifetime`` is ``None`` when the response carries no usable
    freshness information.
    """

    action: str
    reason: str
    freshness_lifetime: float | None
    current_age: float

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_delta(value: str | None) -> int | None:
    """Return a delta-seconds value, or ``None`` when it is malformed."""
    if value is None or not (value.isascii() and value.isdigit()):
        return None
    digits = value.lstrip("0") or "0"
    # Checking the length first avoids the int() limit on very long strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1], flags=re.DOTALL)
    return value


def _field_names(value: str | None) -> set[str]:
    return {name.strip().lower() for name in (value or "").split(",") if name.strip()}


def _lines(value: HeaderValue | None) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def parse_cache_control(header: HeaderValue | None) -> CacheControl:
    """Parse a ``Cache-Control`` header, given as one string or several lines.

    Directive names are case-insensitive, and the same function serves request
    and response headers. Malformed directives are recorded, never raised.
    """
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    fields: dict[str, set[str]] = {"no-cache": set(), "private": set()}
    extensions: dict[str, str | None] = {}
    malformed: set[str] = set()

    for line in _lines(header):
        for member in _MEMBER.findall(line):
            member = member.strip()
            if not member:
                continue
            raw_name, separator, raw_value = member.partition("=")
            name = raw_name.strip().lower()
            value = _unquote(raw_value) if separator else None
            if not _TOKEN.fullmatch(name):
                malformed.add(name)
            elif name in _DELTA_DIRECTIVES:
                if name == "max-stale" and value is None:
                    delta: int | None = MAX_DELTA_SECONDS
                else:
                    delta = _parse_delta(value)
                if delta is None:
                    malformed.add(name)
                else:
                    deltas.setdefault(name, delta)
            elif name in _FLAG_DIRECTIVES:
                flags.add(name)
                if name in fields:
                    fields[name] |= _field_names(value)
            else:
                extensions.setdefault(name, value)

    for name in malformed:
        deltas.pop(name, None)

    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        max_stale=deltas.get("max-stale"),
        min_fresh=deltas.get("min-fresh"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        no_cache_fields=tuple(sorted(fields["no-cache"])),
        private_fields=tuple(sorted(fields["private"])),
        extensions=tuple((name, extensions[name]) for name in sorted(extensions)),
        malformed=tuple(sorted(malformed)),
    )


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header; ``None`` when it is absent or malformed.

    Only the first member of a list is used, as RFC 9111 section 5.1 advises.
    """
    if value is None:
        return None
    return _parse_delta(value.split(",", 1)[0].strip())


def _parse_date(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (TypeError, ValueError, OverflowError, IndexError):
        return None


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: str | None = None,
    date: float | None = None,
) -> float | None:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` (shared caches only) overrides ``max-age``, which overrides
    ``expires`` minus ``date``. ``expires`` is the raw header value and
    ``date`` an epoch timestamp; an invalid ``expires`` means already expired.
    ``None`` means that there is no usable freshness information, including
    when the applicable directive is malformed.
    """
    if shared:
        if "s-maxage" in response.malformed:
            return None
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.malformed:
        return None
    if response.max_age is not None:
        return response.max_age
    if expires is None or date is None:
        return None
    expires_at = _parse_date(expires)
    return 0 if expires_at is None else max(0, expires_at - date)


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age: int | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    All times are epoch timestamps. ``request_time`` and ``date`` default to
    ``response_time`` and ``age`` to 0. Clock skew never yields a negative age.
    """
    apparent_age = 0 if date is None else max(0, response_time - date)
    response_delay = 0 if request_time is None else max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, (age or 0) + response_delay)
    return corrected_initial_age + max(0, now - response_time)


def _request_forces_revalidation(
    request: CacheControl, response: CacheControl, lifetime: float, age: float
) -> str | None:
    """Return why the request's age limits reject the response, if they do."""
    if not (response.immutable and lifetime > age):
        if "max-age" in request.malformed:
            return "malformed request max-age"
        if request.max_age is not None and (request.max_age == 0 or age > request.max_age):
            return "request max-age exceeded"
    if "min-fresh" in request.malformed:
        return "malformed request min-fresh"
    if request.min_fresh is not None and lifetime - age < request.min_fresh:
        return "request min-fresh not met"
    return None


def decide_cache_action(
    response: CacheControl,
    request: CacheControl,
    *,
    lifetime: float | None,
    age: float,
    shared: bool,
    authorized: bool = False,
) -> CacheDecision:
    """Choose the action for a response of the given lifetime and age.

    ``authorized`` tells whether the request had an ``Authorization`` header,
    which restricts shared caches (RFC 9111 section 3.5).
    """

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store:
        return decision(BYPASS, "response no-store")
    if request.no_store:
        return decision(BYPASS, "request no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in shared cache")
    if shared and authorized and not (
        response.public or response.must_revalidate or response.s_maxage is not None
    ):
        return decision(BYPASS, "authorized request in shared cache")

    if response.no_cache:
        return decision(REVALIDATE, "response no-cache")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache")
    if lifetime is None:
        return decision(REVALIDATE, "no usable freshness information")
    rejection = _request_forces_revalidation(request, response, lifetime, age)
    if rejection is not None:
        return decision(REVALIDATE, rejection)
    if lifetime > age:
        return decision(STORE_FRESH, "fresh")

    if response.must_revalidate:
        return decision(REVALIDATE, "stale with must-revalidate")
    if shared and response.proxy_revalidate:
        return decision(REVALIDATE, "stale with proxy-revalidate")
    if shared and response.s_maxage is not None:
        return decision(REVALIDATE, "stale with s-maxage")
    staleness = age - lifetime
    if response.stale_while_revalidate is not None and staleness <= response.stale_while_revalidate:
        return decision(SERVE_STALE, "within stale-while-revalidate")
    if request.max_stale is not None and staleness <= request.max_stale:
        return decision(SERVE_STALE, "within request max-stale")
    return decision(REVALIDATE, "stale")


def _header_lines(headers: Mapping[str, HeaderValue], name: str) -> list[str]:
    return [line for key, value in headers.items() if key.lower() == name for line in _lines(value)]


def _first_line(headers: Mapping[str, HeaderValue], name: str) -> str | None:
    return next(iter(_header_lines(headers, name)), None)


def evaluate_cache(
    response_headers: Mapping[str, HeaderValue],
    request_headers: Mapping[str, HeaderValue] | None = None,
    *,
    shared: bool,
    now: float,
    response_time: float,
    request_time: float | None = None,
) -> CacheDecision:
    """Decide what a shared or private cache should do with a response.

    Header names are case-insensitive and values are a string or an iterable
    of field lines. Times are epoch timestamps: ``now``, when the response was
    received, and optionally when its request was sent. A missing or invalid
    ``Date`` is replaced by ``response_time``.
    """
    request_headers = request_headers or {}
    response = parse_cache_control(_header_lines(response_headers, "cache-control"))
    request = parse_cache_control(_header_lines(request_headers, "cache-control"))
    date = _parse_date(_first_line(response_headers, "date"))
    if date is None:
        date = response_time
    return decide_cache_action(
        response,
        request,
        lifetime=freshness_lifetime(
            response, shared=shared, expires=_first_line(response_headers, "expires"), date=date
        ),
        age=current_age(
            now=now,
            response_time=response_time,
            request_time=request_time,
            date=date,
            age=parse_age(_first_line(response_headers, "age")),
        ),
        shared=shared,
        authorized=bool(_header_lines(request_headers, "authorization")),
    )
