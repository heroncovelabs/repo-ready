"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, quoted values are honoured (commas inside quotes do not
split directives) and the first occurrence of a repeated directive wins.
Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
``delta-seconds`` (RFC 9111 §1.2.2): a missing, negative or non-integer value
never raises; the directive is recorded in :attr:`CacheControl.invalid` and
left unset.

``freshness_lifetime`` (§4.2.1), ``current_age`` (§4.2.3) and ``decide``
combine those records into one of four deterministic actions:

- ``bypass``: ``no-store`` on either side, or ``private`` in a shared cache;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window (RFC 5861), so it may be served while a
  background revalidation runs;
- ``revalidate``: anything else, including responses whose governing
  freshness directive was malformed, which §4.2.1 says to treat as stale.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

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
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 §1.2.2: delta-seconds larger than this are clamped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = {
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
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; ``None`` means absent or invalid."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the inputs that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...]

    @property
    def fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is not one."""
    if value is None or not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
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
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; unknown directives are ignored."""
    if not header:
        return CacheControl()
    values: dict[str, object] = {}
    invalid: set[str] = set()
    seen: set[str] = set()
    for part in _split_directives(header):
        name, has_value, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value.strip())) if has_value else None
            if seconds is None:
                invalid.add(name)
            else:
                values[_AGE_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, invalid=frozenset(invalid))  # type: ignore[arg-type]


def _coerce(directives: CacheControl | str | None) -> CacheControl:
    if isinstance(directives, CacheControl):
        return directives
    return parse_cache_control(directives)


def _governing_directive(response: CacheControl, shared: bool) -> str | None:
    """Return the directive that sets the freshness lifetime, if any."""
    present = {"max-age"} if response.max_age is not None else set()
    if response.s_maxage is not None:
        present.add("s-maxage")
    present |= response.invalid
    if shared and "s-maxage" in present:
        return "s-maxage"
    return "max-age" if "max-age" in present else None


def freshness_lifetime(
    response: CacheControl | str | None,
    *,
    shared: bool,
    expires: int | None = None,
    date: int | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 §4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; both fall back to
    ``Expires - Date``. A malformed governing directive yields ``0`` (stale),
    and no heuristic freshness is applied.
    """
    response = _coerce(response)
    governing = _governing_directive(response, shared)
    if governing == "s-maxage":
        return response.s_maxage or 0
    if governing == "max-age":
        return response.max_age or 0
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age_value: int = 0,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 §4.2.3).

    Without a ``Date`` header the response time stands in for it.
    """
    date_value = response_time if date is None else date
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = max(0, age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl | str | None,
    response: CacheControl | str | None,
    *,
    age: int,
    shared: bool,
    expires: int | None = None,
    date: int | None = None,
) -> CacheDecision:
    """Decide how a cache should handle ``response`` for ``request``.

    ``age`` is the stored response's current age (see :func:`current_age`)
    and ``shared`` selects shared-cache rules (``s-maxage``, ``private``).
    """
    request = _coerce(request)
    response = _coerce(response)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: str, *reasons: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reasons)

    if response.no_store:
        return result(BYPASS, "response no-store")
    if request.no_store:
        return result(BYPASS, "request no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = lifetime > age
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    governing = _governing_directive(response, shared)
    if governing in response.invalid:
        stale_reason = f"malformed {governing}"
    else:
        stale_reason = "stale"
    # §5.2.2.10: s-maxage implies proxy-revalidate, so shared caches never serve it stale.
    if governing == "s-maxage":
        return result(REVALIDATE, stale_reason, "s-maxage forbids serving stale")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, stale_reason, "within stale-while-revalidate")
    return result(REVALIDATE, stale_reason)
