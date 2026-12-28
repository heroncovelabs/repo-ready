"""Validate and normalize HTTP/HTTPS URLs before fetching them (variant d28d-122).

``sanitize_url`` accepts a single URL string and returns a ``SanitizedUrl``
with a canonical form:

- scheme and host are lowercased, internationalized hosts are IDNA-encoded,
  and a trailing dot on the host is removed;
- default ports (80 for http, 443 for https) are dropped;
- ``.`` and ``..`` path segments are resolved, an empty path becomes ``/``,
  and percent escapes are uppercased;
- query parameters are sorted by name then value;
- the fragment is discarded, since it is never sent to a server.

To limit server-side request forgery (SSRF), URLs carrying credentials or
ambiguous numeric hosts such as ``0x7f.1`` are always rejected, and URLs
naming ``localhost`` or non-public IP addresses (private, loopback,
link-local, reserved, multicast, including IPv4-mapped IPv6) are rejected
unless the policy allows private targets.  A ``UrlPolicy`` may also restrict
hosts to an allowlist of exact names or ``*.``-prefixed suffix patterns.

``sanitize_urls`` applies the same checks to many URLs and returns unique
results sorted by their canonical form.  Every rejection raises
``UrlSanitizeError``; non-string inputs raise ``TypeError``.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

ALLOWED_SCHEMES = ("http", "https")
DEFAULT_PORTS = {"http": 80, "https": 443}
DEFAULT_MAX_LENGTH = 2048

_MAX_HOST_LENGTH = 253
_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)$")
_FORBIDDEN_CHAR_RE = re.compile(r"[\x00-\x20\x7f\\]")
_BAD_ESCAPE_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_ESCAPE_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_PATH_SAFE = "/%:@!$&'()*+,;=-._~"

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


class UrlSanitizeError(ValueError):
    """Raised when a URL is malformed or violates the sanitization policy."""


@dataclass(frozen=True)
class UrlPolicy:
    """Rules applied by ``sanitize_url``.

    ``allowed_hosts`` holds exact host names or ``*.example.com`` patterns
    matching any subdomain (but not ``example.com`` itself).  An empty
    allowlist permits every public host.
    """

    allowed_hosts: frozenset[str] = field(default_factory=frozenset)
    allow_private: bool = False
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        if isinstance(self.allowed_hosts, str) or not isinstance(
            self.allowed_hosts, (set, frozenset, list, tuple)
        ):
            raise TypeError("allowed_hosts must be a collection of host strings")
        if not isinstance(self.allow_private, bool):
            raise TypeError("allow_private must be a bool")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int):
            raise TypeError("max_length must be an int")
        if self.max_length < 1:
            raise ValueError("max_length must be at least 1")
        object.__setattr__(
            self,
            "allowed_hosts",
            frozenset(_normalize_pattern(entry) for entry in self.allowed_hosts),
        )

    def permits_host(self, host: str) -> bool:
        """Return whether a normalized host passes the allowlist."""
        if not self.allowed_hosts:
            return True
        if host in self.allowed_hosts:
            return True
        return any(
            pattern.startswith("*.") and host.endswith(pattern[1:])
            for pattern in self.allowed_hosts
        )


@dataclass(frozen=True)
class SanitizedUrl:
    """A validated URL split into its canonical components."""

    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]

    @property
    def url(self) -> str:
        netloc = f"[{self.host}]" if ":" in self.host else self.host
        if self.port is not None:
            netloc = f"{netloc}:{self.port}"
        result = f"{self.scheme}://{netloc}{self.path}"
        if self.query:
            result = f"{result}?{urlencode(self.query, quote_via=quote)}"
        return result

    def __str__(self) -> str:
        return self.url


def sanitize_url(url: str, policy: UrlPolicy | None = None) -> SanitizedUrl:
    """Validate ``url`` against ``policy`` and return its canonical form."""
    if not isinstance(url, str):
        raise TypeError("url must be a string")
    policy = policy if policy is not None else UrlPolicy()
    if not url:
        raise UrlSanitizeError("url is empty")
    if len(url) > policy.max_length:
        raise UrlSanitizeError(f"url exceeds {policy.max_length} characters")
    if _FORBIDDEN_CHAR_RE.search(url):
        raise UrlSanitizeError("url contains whitespace, control characters, or backslashes")
    if _BAD_ESCAPE_RE.search(url):
        raise UrlSanitizeError("url contains an invalid percent escape")

    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise UrlSanitizeError(f"url is malformed: {exc}") from None

    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise UrlSanitizeError("url scheme must be http or https")
    if "@" in parts.netloc:
        raise UrlSanitizeError("url must not contain credentials")
    if port == 0:
        raise UrlSanitizeError("url port must be between 1 and 65535")
    if port == DEFAULT_PORTS[scheme]:
        port = None

    host = _normalize_host(parts.hostname or "")
    _check_target(host, policy)
    if not policy.permits_host(host):
        raise UrlSanitizeError(f"host {host!r} is not in the allowlist")

    return SanitizedUrl(
        scheme=scheme,
        host=host,
        port=port,
        path=_normalize_path(parts.path),
        query=tuple(sorted(parse_qsl(parts.query, keep_blank_values=True))),
    )


def sanitize_urls(
    urls: Iterable[str], policy: UrlPolicy | None = None
) -> tuple[SanitizedUrl, ...]:
    """Sanitize every URL, returning unique results sorted by canonical URL.

    The first invalid entry raises ``UrlSanitizeError`` naming its index.
    """
    if isinstance(urls, str):
        raise TypeError("urls must be an iterable of strings, not a string")
    unique: dict[str, SanitizedUrl] = {}
    for index, url in enumerate(urls):
        try:
            result = sanitize_url(url, policy)
        except UrlSanitizeError as exc:
            raise UrlSanitizeError(f"urls[{index}]: {exc}") from None
        except TypeError as exc:
            raise TypeError(f"urls[{index}]: {exc}") from None
        unique.setdefault(result.url, result)
    return tuple(unique[key] for key in sorted(unique))


def _normalize_pattern(entry: object) -> str:
    if not isinstance(entry, str):
        raise TypeError("allowed_hosts entries must be strings")
    wildcard = entry.startswith("*.")
    host = _normalize_host(entry[2:] if wildcard else entry)
    return f"*.{host}" if wildcard else host


def _normalize_host(host: str) -> str:
    host = host.lower()
    if host.endswith(".") and not host.endswith(".."):
        host = host[:-1]
    if not host:
        raise UrlSanitizeError("url host is empty")
    if "%" in host and ":" in host:
        raise UrlSanitizeError("IPv6 zone identifiers are not supported")
    address = _parse_ip(host)
    if address is not None:
        return address.compressed
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UrlSanitizeError(f"host {host!r} is not a valid domain name") from None
    labels = host.split(".")
    if len(host) > _MAX_HOST_LENGTH or not all(_LABEL_RE.match(label) for label in labels):
        raise UrlSanitizeError(f"host {host!r} is not a valid domain name")
    if _NUMERIC_LABEL_RE.match(labels[-1]):
        raise UrlSanitizeError(f"host {host!r} is an ambiguous numeric address")
    return host


def _parse_ip(host: str) -> IPAddress | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _check_target(host: str, policy: UrlPolicy) -> None:
    if policy.allow_private:
        return
    address = _parse_ip(host)
    if address is None:
        if host == "localhost" or host.endswith(".localhost"):
            raise UrlSanitizeError("localhost targets are not allowed")
        return
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if not address.is_global or address.is_multicast:
        raise UrlSanitizeError(f"address {host!r} is not publicly routable")


def _normalize_path(path: str) -> str:
    output: list[str] = []
    for segment in path.split("/")[1:]:
        if segment == "..":
            if output:
                output.pop()
        elif segment != ".":
            output.append(segment)
    if path.split("/")[-1] in (".", ".."):
        output.append("")
    normalized = "/" + "/".join(output)
    normalized = quote(normalized, safe=_PATH_SAFE)
    return _ESCAPE_RE.sub(lambda match: match.group(0).upper(), normalized)
