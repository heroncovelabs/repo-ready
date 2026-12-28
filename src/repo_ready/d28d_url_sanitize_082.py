"""Validate and normalize HTTP/HTTPS URLs (variant d28d-082).

The sanitizer lowercases the scheme and host, drops default ports, fragments
and empty paths, sorts query parameters, enforces an optional host allowlist
and rejects hosts that resolve literally to private or otherwise non-global
addresses (a basic SSRF guard). Only the standard library is used.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

DEFAULT_PORTS = {"http": 80, "https": 443}
DEFAULT_MAX_LENGTH = 2048
MAX_HOST_LENGTH = 253

_LABEL = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$")
_NUMERIC_LABEL = re.compile(r"^(0x[0-9a-f]*|[0-9]+)$")
_FORBIDDEN_CHARS = re.compile(r"[\x00-\x20\x7f\\]")


class UrlSanitizeError(ValueError):
    """Raised when a URL or policy fails validation."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules applied by :func:`sanitize_url`.

    ``allowed_hosts`` holds exact host names or ``*.example.com`` wildcards
    (matching subdomains only). An empty allowlist accepts any public host.
    """

    allowed_hosts: tuple[str, ...] = ()
    allow_private: bool = False
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        if not isinstance(self.allowed_hosts, tuple):
            raise TypeError("allowed_hosts must be a tuple of strings")
        normalized = []
        for entry in self.allowed_hosts:
            if not isinstance(entry, str):
                raise TypeError("allowed_hosts must be a tuple of strings")
            pattern = entry.strip().lower().rstrip(".")
            bare = pattern[2:] if pattern.startswith("*.") else pattern
            if not bare or not _is_valid_hostname(bare):
                raise UrlSanitizeError(f"invalid allowed host: {entry!r}")
            normalized.append(pattern)
        object.__setattr__(self, "allowed_hosts", tuple(sorted(set(normalized))))
        if not isinstance(self.allow_private, bool):
            raise TypeError("allow_private must be a bool")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int):
            raise TypeError("max_length must be an int")
        if self.max_length < 1:
            raise UrlSanitizeError("max_length must be positive")

    def permits_host(self, host: str) -> bool:
        """Return whether ``host`` (already normalized) matches the allowlist."""
        if not self.allowed_hosts:
            return True
        for pattern in self.allowed_hosts:
            if pattern.startswith("*."):
                if host.endswith(pattern[1:]):
                    return True
            elif host == pattern:
                return True
        return False


@dataclass(frozen=True)
class SanitizedUrl:
    """A normalized URL and its components."""

    url: str
    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]


def sanitize_url(raw: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Validate ``raw`` against ``policy`` and return its normalized form."""
    if not isinstance(raw, str):
        raise TypeError("url must be a string")
    policy = policy if policy is not None else SanitizePolicy()
    text = raw.strip()
    if not text:
        raise UrlSanitizeError("url is empty")
    if len(text) > policy.max_length:
        raise UrlSanitizeError(f"url exceeds {policy.max_length} characters")
    if _FORBIDDEN_CHARS.search(text):
        raise UrlSanitizeError("url contains whitespace, control or backslash characters")

    try:
        parts = urlsplit(text)
    except ValueError:
        raise UrlSanitizeError("url is malformed") from None
    scheme = parts.scheme.lower()
    if scheme not in DEFAULT_PORTS:
        raise UrlSanitizeError(f"unsupported scheme: {parts.scheme or '(none)'!r}")
    if not parts.netloc:
        raise UrlSanitizeError("url has no host")
    if "@" in parts.netloc:
        raise UrlSanitizeError("url must not contain credentials")
    try:
        port = parts.port
    except ValueError:
        raise UrlSanitizeError("url has an invalid port") from None
    if port == 0:
        raise UrlSanitizeError("url has an invalid port")
    if port == DEFAULT_PORTS[scheme]:
        port = None

    host, address = _normalize_host(parts.hostname or "")
    if not policy.allow_private:
        _reject_private(host, address)
    if not policy.permits_host(host):
        raise UrlSanitizeError(f"host is not allowed: {host}")

    path = parts.path or "/"
    query = tuple(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    netloc = f"[{host}]" if isinstance(address, ipaddress.IPv6Address) else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    url = f"{scheme}://{netloc}{path}"
    if query:
        url = f"{url}?{urlencode(query, quote_via=quote)}"
    return SanitizedUrl(url=url, scheme=scheme, host=host, port=port, path=path, query=query)


def sanitize_urls(
    raws: Iterable[str], policy: SanitizePolicy | None = None
) -> tuple[SanitizedUrl, ...]:
    """Sanitize every URL, returning unique results sorted by normalized URL.

    The first invalid entry aborts the batch with an error naming its index.
    """
    if isinstance(raws, (str, bytes)):
        raise TypeError("raws must be an iterable of strings, not a single string")
    results: dict[str, SanitizedUrl] = {}
    for index, raw in enumerate(raws):
        try:
            sanitized = sanitize_url(raw, policy)
        except (TypeError, UrlSanitizeError) as exc:
            raise type(exc)(f"entry {index}: {exc}") from None
        results[sanitized.url] = sanitized
    return tuple(results[url] for url in sorted(results))


def _normalize_host(
    hostname: str,
) -> tuple[str, ipaddress.IPv4Address | ipaddress.IPv6Address | None]:
    host = hostname.lower().rstrip(".")
    if not host:
        raise UrlSanitizeError("url has no host")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None:
        return address.compressed, address
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UrlSanitizeError(f"invalid host: {hostname!r}") from None
    if not _is_valid_hostname(host):
        raise UrlSanitizeError(f"invalid host: {hostname!r}")
    if all(_NUMERIC_LABEL.match(label) for label in host.split(".")):
        raise UrlSanitizeError(f"ambiguous numeric host: {hostname!r}")
    return host, None


def _is_valid_hostname(host: str) -> bool:
    if len(host) > MAX_HOST_LENGTH:
        return False
    return all(_LABEL.match(label) for label in host.split("."))


def _reject_private(
    host: str, address: ipaddress.IPv4Address | ipaddress.IPv6Address | None
) -> None:
    if address is None:
        if host == "localhost" or host.endswith(".localhost"):
            raise UrlSanitizeError(f"host resolves to a private address: {host}")
        return
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if not address.is_global or address.is_multicast:
        raise UrlSanitizeError(f"host is a private or reserved address: {host}")
