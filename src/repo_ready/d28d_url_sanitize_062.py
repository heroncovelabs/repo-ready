"""Validate and normalize HTTP/HTTPS URLs with host allowlists and SSRF guards.

Pure standard library.  :func:`sanitize_url` takes one URL string and returns
a :class:`SanitizedUrl` whose ``url`` is the normalized form:

- the scheme must be ``http`` or ``https``; it is lower-cased;
- the host is required, lower-cased, and must match ``allowed_hosts`` when
  that allowlist is given (an entry ``example.com`` also admits its
  subdomains; entries are matched case-insensitively);
- URLs carrying user information (``user:pass@``) are rejected;
- the default port (80 for http, 443 for https) is dropped; other ports must
  be in 1..65535;
- hosts that are ``localhost`` or IP literals in private, loopback,
  link-local, multicast, reserved or unspecified ranges are rejected unless
  ``allow_private=True`` (SSRF guard; no DNS lookups are performed);
- query parameters are sorted by (key, value) so equivalent queries compare
  equal; the fragment is dropped;
- the path is kept as given, with an empty path becoming ``/``.

Malformed input raises :class:`UrlSanitizeError`, a :class:`ValueError`.
:func:`sanitize_urls` applies the same rules to many URLs, returning the
normalized values sorted and de-duplicated.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

__all__ = [
    "MAX_URL_LENGTH",
    "SanitizedUrl",
    "UrlSanitizeError",
    "sanitize_url",
    "sanitize_urls",
]

#: Longest accepted input URL, in characters.
MAX_URL_LENGTH = 2048

_DEFAULT_PORTS = {"http": 80, "https": 443}
_SCHEMES = frozenset(_DEFAULT_PORTS)


class UrlSanitizeError(ValueError):
    """Raised when a URL is malformed or rejected by policy."""


@dataclass(frozen=True)
class SanitizedUrl:
    """A validated, normalized URL and its parts."""

    url: str
    scheme: str
    host: str
    port: int
    path: str
    query: tuple[tuple[str, str], ...]


def _is_private_address(host: str) -> bool:
    """Return True when ``host`` is localhost or a non-public IP literal."""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    bare = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    try:
        address = ipaddress.ip_address(bare)
    except ValueError:
        return False
    return (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )


def _host_allowed(host: str, allowed: frozenset[str]) -> bool:
    return any(host == entry or host.endswith("." + entry) for entry in allowed)


def _normalize_allowlist(allowed_hosts: Iterable[str] | None) -> frozenset[str] | None:
    if allowed_hosts is None:
        return None
    if isinstance(allowed_hosts, str):
        raise UrlSanitizeError("allowed_hosts must be an iterable of host names, not a string")
    entries: set[str] = set()
    for entry in allowed_hosts:
        if not isinstance(entry, str) or not entry.strip():
            raise UrlSanitizeError(f"invalid allowed host: {entry!r}")
        cleaned = entry.strip().lower().rstrip(".")
        if not cleaned or "/" in cleaned or ":" in cleaned or " " in cleaned:
            raise UrlSanitizeError(f"invalid allowed host: {entry!r}")
        entries.add(cleaned)
    if not entries:
        raise UrlSanitizeError("allowed_hosts must not be empty when given")
    return frozenset(entries)


def _parse_port(raw_port: int | None, scheme: str) -> int:
    if raw_port is None:
        return _DEFAULT_PORTS[scheme]
    if not 1 <= raw_port <= 65535:
        raise UrlSanitizeError(f"port out of range: {raw_port}")
    return raw_port


_HOST_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"


def _validate_host(host: str) -> None:
    if len(host) > 253 or not all(
        label and len(label) <= 63 and label.isascii() for label in host.split(".")
    ):
        raise UrlSanitizeError(f"invalid host: {host!r}")
    if not re.fullmatch(rf"{_HOST_LABEL}(?:\.{_HOST_LABEL})*", host):
        raise UrlSanitizeError(f"invalid host: {host!r}")


def _sanitize_query(raw_query: str) -> tuple[tuple[str, str], ...]:
    pairs = parse_qsl(raw_query, keep_blank_values=True, strict_parsing=False)
    return tuple(sorted(pairs))


def sanitize_url(
    url: object,
    *,
    allowed_hosts: Iterable[str] | None = None,
    allow_private: bool = False,
) -> SanitizedUrl:
    """Validate and normalize one HTTP/HTTPS URL.

    ``allowed_hosts`` is an optional iterable of host names; when given the
    URL host must equal one of them or be a subdomain of one.  Private,
    loopback and other non-public addresses are rejected unless
    ``allow_private`` is true.

    Raises :class:`UrlSanitizeError` for a non-string or empty input, input
    longer than :data:`MAX_URL_LENGTH`, whitespace or control characters,
    an unsupported scheme, a missing or malformed host, user information,
    an out-of-range port, a host outside the allowlist, or a private address.
    """
    if not isinstance(url, str):
        raise UrlSanitizeError(f"url must be a string, got {type(url).__name__}")
    if not url.strip():
        raise UrlSanitizeError("url must not be empty")
    if len(url) > MAX_URL_LENGTH:
        raise UrlSanitizeError(f"url longer than {MAX_URL_LENGTH} characters")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F or ch == "\\" for ch in url):
        raise UrlSanitizeError("url contains whitespace, control or backslash characters")
    allowlist = _normalize_allowlist(allowed_hosts)

    try:
        parts = urlsplit(url)
        raw_port = parts.port
    except ValueError as exc:
        raise UrlSanitizeError(f"malformed url: {exc}") from None

    scheme = parts.scheme.lower()
    if scheme not in _SCHEMES:
        raise UrlSanitizeError(f"unsupported scheme: {parts.scheme!r}")
    if "@" in parts.netloc:
        raise UrlSanitizeError("url must not contain user information")
    host = (parts.hostname or "").rstrip(".")
    if not host:
        raise UrlSanitizeError("url has no host")
    if ":" in host:
        try:
            ipaddress.IPv6Address(host)
        except ValueError:
            raise UrlSanitizeError(f"invalid host: {host!r}") from None
    else:
        _validate_host(host)

    port = _parse_port(raw_port, scheme)
    if not allow_private and _is_private_address(host):
        raise UrlSanitizeError(f"private or local address rejected: {host}")
    if allowlist is not None and not _host_allowed(host, allowlist):
        raise UrlSanitizeError(f"host not in allowlist: {host}")

    path = parts.path or "/"
    query = _sanitize_query(parts.query)
    netloc = f"[{host}]" if ":" in host else host
    if port != _DEFAULT_PORTS[scheme]:
        netloc = f"{netloc}:{port}"
    normalized = f"{scheme}://{netloc}{quote(path, safe='/%:@!$&()*+,;=-._~')}"
    if query:
        normalized += "?" + urlencode(query)
    return SanitizedUrl(
        url=normalized,
        scheme=scheme,
        host=host,
        port=port,
        path=path,
        query=query,
    )


def sanitize_urls(
    urls: Iterable[object],
    *,
    allowed_hosts: Iterable[str] | None = None,
    allow_private: bool = False,
) -> tuple[SanitizedUrl, ...]:
    """Sanitize every URL, de-duplicate by normalized form, sort by it.

    Any malformed or rejected URL raises :class:`UrlSanitizeError`.
    ``urls`` must be an iterable of strings; a bare string is rejected.
    """
    if isinstance(urls, (str, bytes)):
        raise UrlSanitizeError("urls must be an iterable of URL strings, not a string")
    allowlist = _normalize_allowlist(allowed_hosts)
    seen: dict[str, SanitizedUrl] = {}
    for url in urls:
        item = sanitize_url(url, allowed_hosts=allowlist, allow_private=allow_private)
        seen.setdefault(item.url, item)
    return tuple(seen[key] for key in sorted(seen))
