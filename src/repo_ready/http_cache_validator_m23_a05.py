"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively,
quoted arguments are unquoted, and unknown directives are ignored. Malformed
delta-seconds arguments (negative, non-integer, missing) never raise: the
directive is recorded in ``CacheControl.errors`` and its value left unset.

``freshness_lifetime`` and ``current_age`` implement RFC 9111 sections 4.2.1
and 4.2.3. ``decide`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: the response must be validated before reuse (``no-cache``,
  stale beyond any ``stale-while-revalidate`` window, or a request
  ``no-cache``/``max-age`` that the stored response does not satisfy);
- ``serve_stale``: stale, but within the ``stale-while-revalidate`` window;
- ``store_fresh``: fresh and reusable as-is.

A malformed ``max-age``/``s-maxage`` makes the response stale, as RFC 9111
section 4.2.1 asks for invalid freshness information. A fresh ``immutable``
response (RFC 8246) ignores a request ``no-cache``, i.e. a plain reload.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
_DELTA_SECONDS_CAP = 2**31

_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}
_DELTA_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}


@dataclass
class CacheControl:
    """Parsed ``Cache-Control`` directives; ``None`` means absent or malformed."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    errors: list[str] = field(default_factory=list)

    def is_malformed(self, directive: str) -> bool:
        """Return True if ``directive`` was present with an invalid argument."""
        prefix = f"{directive.lower()}:"
        return any(error.startswith(prefix) for error in self.errors)


@dataclass(frozen=True)
class CacheDecision:
    """The action for a stored response, with the numbers that justify it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif char == "\\" and in_quotes:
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


def _parse_delta_seconds(raw: str | None) -> int | None:
    """Parse RFC 9111 delta-seconds (``1*DIGIT``); return None if malformed."""
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _DELTA_SECONDS_CAP)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    The first occurrence of a delta-seconds directive wins; later duplicates
    are ignored.
    """
    parsed = CacheControl()
    if not header:
        return parsed
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _FLAG_DIRECTIVES:
            setattr(parsed, _FLAG_DIRECTIVES[name], True)
        elif name in _DELTA_DIRECTIVES and name not in seen:
            seen.add(name)
            seconds = _parse_delta_seconds(raw_value if sep else None)
            if seconds is None:
                parsed.errors.append(
                    f"{name}: invalid delta-seconds {raw_value.strip()!r}"
                )
            else:
                setattr(parsed, _DELTA_DIRECTIVES[name], seconds)
    return parsed


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; both fall back to
    ``Expires - Date``. A malformed governing directive yields 0 (stale), and
    no explicit freshness information also yields 0 (no heuristics).
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if response.is_malformed("s-maxage"):
            return 0
    if response.max_age is not None:
        return response.max_age
    if response.is_malformed("max-age"):
        return 0
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch. A missing or malformed ``Age`` header
    counts as 0; a missing ``Date`` counts as the response time.
    """
    age_value = _parse_delta_seconds(age_header) or 0
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    lifetime: int | None = None,
    request: CacheControl | None = None,
) -> CacheDecision:
    """Choose the cache action for a stored ``response`` of the given ``age``.

    ``lifetime`` defaults to :func:`freshness_lifetime` without ``Expires``.
    """
    request = request or CacheControl()
    if lifetime is None:
        lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires validation before reuse")

    if lifetime > age:
        if request.no_cache and not response.immutable:
            return result(REVALIDATE, "request no-cache requires validation")
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "response is older than request max-age")
        return result(STORE_FRESH, "response is fresh")

    window = response.stale_while_revalidate
    if window is not None and age <= lifetime + window and not request.no_cache:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
