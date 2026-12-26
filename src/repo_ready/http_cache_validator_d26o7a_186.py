"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are case-insensitive.  Numeric
directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) accept only
the digits ``0``-``9``, optionally inside double quotes.  Values above
``2**31`` count as ``2**31``.  A missing, negative or otherwise non-digit value
is recorded as malformed rather than raising.

``decide_cache_action`` chooses one of four deterministic actions:

* ``store_fresh``  - store the response and serve it as fresh.
* ``serve_stale``  - serve the stale response while it is revalidated in the
  background (``stale-while-revalidate``).
* ``revalidate``   - the stored response must be revalidated before use.
* ``bypass``       - do not store or use the response at all.

Rules that apply to shared caches only: a malformed ``s-maxage`` does not fall
back to ``max-age`` (the response is treated as already stale), a valid
``s-maxage`` overrides ``max-age``, and ``private`` responses are not stored.
A private cache ignores ``s-maxage`` entirely.  ``no-store`` in either the
request or the response takes precedence over every other rule.  Only the
standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Optional, Union

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheAction",
    "CacheControl",
    "Decision",
    "current_age",
    "decide_cache_action",
    "evaluate",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

#: Delta-seconds above this value are clamped to it (RFC 9111, 1.2.2).
MAX_DELTA_SECONDS = 2**31

_DIGITS_RE = re.compile(r"[0-9]+")

_NUMERIC_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


class CacheAction(str, Enum):
    """Deterministic action a cache takes for a request/response pair."""

    STORE_FRESH = "store_fresh"
    SERVE_STALE = "serve_stale"
    REVALIDATE = "revalidate"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``malformed`` holds the lower-case names of directives whose value was
    invalid; the corresponding typed field is ``None`` for those.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: frozenset = field(default_factory=frozenset)

    def is_malformed(self, name: str) -> bool:
        return name.lower() in self.malformed


@dataclass(frozen=True)
class Decision:
    """Outcome of :func:`decide_cache_action` with a human-readable reason."""

    action: CacheAction
    reason: str


def parse_delta_seconds(raw: Optional[str]) -> Optional[int]:
    """Return the delta-seconds value of ``raw`` or ``None`` if malformed.

    Accepts optional surrounding whitespace and an optional pair of double
    quotes around the digits.  Anything else (empty, negative, signed,
    fractional, non-digit text, ``None``) yields ``None``.
    """
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> Iterable[str]:
    """Split on commas that are not inside double-quoted strings."""
    parts = []
    buf = []
    in_quotes = False
    escaped = False
    for ch in header:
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
    return parts


def parse_cache_control(header: Union[str, Iterable[str], None]) -> CacheControl:
    """Parse one or more ``Cache-Control`` header values.

    ``header`` may be ``None`` (no header), a single string, or an iterable of
    field values which are joined with commas.  This function never raises for
    malformed input; problems are reported through ``CacheControl.malformed``.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(v for v in header if v is not None)

    values: dict[str, int] = {}
    malformed: set[str] = set()
    flags: set[str] = set()

    for part in _split_directives(header):
        part = part.strip()
        if not part:
            continue
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name:
            continue
        value = raw_value.strip() if sep else None

        if name in _NUMERIC_DIRECTIVES:
            if name in malformed:
                continue
            parsed = parse_delta_seconds(value) if value is not None else None
            previous = values.get(name)
            if parsed is None or (previous is not None and previous != parsed):
                # Missing/invalid values and conflicting duplicates are invalid
                # (RFC 9111, 4.2.1); the directive is then unusable.
                malformed.add(name)
                values.pop(name, None)
            else:
                values[name] = parsed
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (e.g. private="Set-Cookie") are accepted
            # and the directive applies to the whole response.
            flags.add(name)
        # Unknown directives are ignored, as RFC 9111 requires.

    def num(name: str) -> Optional[int]:
        return values.get(name)

    return CacheControl(
        max_age=num("max-age"),
        s_maxage=num("s-maxage"),
        stale_while_revalidate=num("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=frozenset(malformed),
    )


def freshness_lifetime(cc: CacheControl, *, shared: bool) -> Optional[int]:
    """Return the freshness lifetime in seconds, or ``None`` if not explicit.

    For a shared cache a valid ``s-maxage`` overrides ``max-age``, and a
    malformed ``s-maxage`` yields ``0`` without falling back to ``max-age``.
    A private cache ignores ``s-maxage`` completely.  A malformed ``max-age``
    yields ``0``.
    """
    if shared:
        if cc.is_malformed("s-maxage"):
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if cc.is_malformed("max-age"):
        return 0
    return cc.max_age


def current_age(age_header: Union[str, None], resident_seconds: int) -> int:
    """Return the current age: the ``Age`` header plus time spent stored.

    A malformed ``Age`` header is treated as the maximum age, so the response
    is never considered fresher than it can be proven to be.  Negative
    ``resident_seconds`` are treated as zero.
    """
    if age_header is None:
        base = 0
    else:
        base = parse_delta_seconds(age_header)
        if base is None:
            base = MAX_DELTA_SECONDS
    return base + max(0, int(resident_seconds))


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    lifetime: Optional[int],
) -> Decision:
    """Choose the cache action for a stored or incoming response.

    ``age`` is the current age (see :func:`current_age`) and ``lifetime`` the
    freshness lifetime (see :func:`freshness_lifetime`).  Checks run in this
    order: ``no-store``, private responses in shared caches, ``no-cache``,
    missing freshness information, request ``max-age``, fresh, then
    ``stale-while-revalidate``, and finally revalidate.
    """
    if request.no_store:
        return Decision(CacheAction.BYPASS, "request no-store")
    if response.no_store:
        return Decision(CacheAction.BYPASS, "response no-store")
    if shared and response.private:
        return Decision(CacheAction.BYPASS, "private response in shared cache")
    if request.no_cache:
        return Decision(CacheAction.REVALIDATE, "request no-cache")
    if response.no_cache:
        return Decision(CacheAction.REVALIDATE, "response no-cache")
    if lifetime is None:
        return Decision(CacheAction.REVALIDATE, "no explicit freshness information")
    if request.max_age is not None and age > request.max_age:
        return Decision(CacheAction.REVALIDATE, "request max-age exceeded")
    if age < lifetime:
        return Decision(CacheAction.STORE_FRESH, "fresh")
    staleness = age - lifetime
    swr = response.stale_while_revalidate
    if swr is not None and staleness < swr:
        return Decision(CacheAction.SERVE_STALE, "stale within stale-while-revalidate")
    return Decision(CacheAction.REVALIDATE, "stale")


def evaluate(
    request_cache_control: Union[str, Iterable[str], None],
    response_cache_control: Union[str, Iterable[str], None],
    *,
    shared: bool,
    age_header: Optional[str] = None,
    resident_seconds: int = 0,
) -> Decision:
    """Parse both headers and return the cache decision in one call."""
    request = parse_cache_control(request_cache_control)
    response = parse_cache_control(response_cache_control)
    age = current_age(age_header, resident_seconds)
    lifetime = freshness_lifetime(response, shared=shared)
    return decide_cache_action(
        request, response, shared=shared, age=age, lifetime=lifetime
    )
