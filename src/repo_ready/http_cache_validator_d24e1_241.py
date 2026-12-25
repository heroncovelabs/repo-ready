"""RFC 9111 ``Cache-Control`` parser and freshness/revalidation decision engine.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into an immutable :class:`CacheControl`.  Directive names are matched
case-insensitively.  Delta-seconds directives (``max-age``, ``s-maxage`` and
``stale-while-revalidate``) must be plain ASCII digits; negative, non-integer
or otherwise malformed values are dropped and recorded in
:attr:`CacheControl.malformed` instead of raising.  The same rule applies to
the ``Age`` header via :func:`parse_age_header`.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1
and 4.2.3.  ``decide_action`` maps a request/response pair, the current age
and the cache kind (shared or private) onto one of four deterministic actions:

* ``store_fresh``   - the stored response is fresh and may be served as-is.
* ``revalidate``    - the stored response must be revalidated with the origin.
* ``serve_stale``   - the response is stale but within its
  ``stale-while-revalidate`` window; serve it and revalidate in the background.
* ``bypass``        - do not use or store the response at all.

Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "CacheAction",
    "CacheControl",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide_action",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

CacheAction = str

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {"no-cache", "no-store", "must-revalidate", "private", "public", "immutable"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``malformed`` lists the raw directives that were rejected (invalid
    delta-seconds, or conflicting duplicates).  Unknown directives are ignored.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: tuple[str, ...] = ()


def parse_delta_seconds(value: object) -> int | None:
    """Return ``value`` as a non-negative integer, or ``None`` if malformed.

    Only a string of ASCII digits is accepted (surrounding whitespace is
    ignored).  Signs, decimals, exponents, quoted values and non-strings are
    rejected.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _DELTA_SECONDS_RE.fullmatch(text):
        return None
    return int(text)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value.  Never raises on bad input."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        return CacheControl(malformed=(repr(header),))

    numbers: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []

    for part in header.split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, raw = part.partition("=")
        name = name.strip().lower()
        raw = raw.strip()
        if name in _DELTA_DIRECTIVES:
            number = parse_delta_seconds(raw) if sep else None
            if number is None:
                malformed.append(part)
                continue
            if name in numbers and numbers[name] != number:
                # Conflicting duplicates are invalid; ignore both values.
                malformed.append(part)
                numbers[name] = None
                continue
            numbers.setdefault(name, number)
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


def parse_age_header(value: str | None) -> int | None:
    """Parse an ``Age`` header; ``None`` when absent or malformed."""
    return parse_delta_seconds(value)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for ``response``.

    A shared cache uses ``s-maxage`` in preference to ``max-age``; a private
    cache ignores ``s-maxage``.  Without either directive the lifetime is 0
    (no heuristic freshness is applied).
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: int | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    ``date_value`` is the origin ``Date`` as epoch seconds (``None`` if absent);
    ``age_value`` is the parsed ``Age`` header (``None`` treated as 0).  The
    result is never negative.
    """
    apparent_age = 0.0
    if date_value is not None:
        apparent_age = max(0.0, response_time - date_value)
    corrected_age_value = (age_value or 0) + (response_time - request_time)
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
) -> CacheAction:
    """Decide what a cache should do with ``response`` at ``age`` seconds.

    Precedence: ``no-store`` (request or response) always bypasses the cache;
    a shared cache bypasses ``private`` responses; ``no-cache`` and an exceeded
    request ``max-age`` force revalidation; then freshness decides between
    ``store_fresh``, ``serve_stale`` (within ``stale-while-revalidate``, and
    not under ``must-revalidate``) and ``revalidate``.
    """
    if age < 0:
        raise ValueError("age must be non-negative")
    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE
    if request.max_age is not None and age > request.max_age:
        return REVALIDATE

    lifetime = freshness_lifetime(response, shared=shared)
    if age < lifetime:
        return STORE_FRESH
    if response.must_revalidate:
        return REVALIDATE
    window = response.stale_while_revalidate or 0
    if window > 0 and age - lifetime <= window:
        return SERVE_STALE
    return REVALIDATE
