"""Validate and normalize HTTP/HTTPS URLs before fetching them (variant d28d-172).

``sanitize_url`` parses a single URL and either returns a :class:`SanitizedUrl`
holding its canonical form or raises :class:`UrlSanitizeError`.  Normalization
lowercases the scheme and host, IDNA-encodes internationalized hosts, drops
default ports, resolves ``.``/``..`` path segments, uppercases percent escapes,
sorts query parameters and (by default) drops the fragment, so equivalent URLs
compare equal.

Validation is strict and aimed at server-side request forgery (SSRF):

* only the schemes in :attr:`SanitizePolicy.allowed_schemes` are accepted;
* whitespace, control characters and backslashes anywhere are rejected, as are
  embedded credentials (``user:pass@host``), which parsers disagree about;
* hosts may be restricted to an allowlist of exact names or ``*.suffix``
  wildcards;
* IP literals that are not globally routable (private, loopback, link-local,
  multicast, reserved, ...), ``localhost`` names and ambiguous numeric hosts
  such as ``2130706433`` or ``0x7f.1`` are rejected.

No DNS resolution is performed, so a public name that resolves to a private
address is not detected here.  ``sanitize_urls`` applies the same rules to a
batch and returns unique results in sorted order.  Only the standard library
is used.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import SplitResult, parse_qsl, quote, urlencode, urlsplit

__all__ = [
    "DEFAULT_MAX_LENGTH",
    "SUPPORTED_SCHEMES",
    "SanitizePolicy",
    "SanitizedUrl",
    "UrlSanitizeError",
    "is_public_ip",
    "sanitize_url",
    "sanitize_urls",
]

SUPPORTED_SCHEMES = ("http", "https")
DEFAULT_PORTS = {"http": 80, "https": 443}
DEFAULT_MAX_LENGTH = 2048
MAX_HOST_LENGTH = 253

_LABEL_RE = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$")
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)$")
_FORBIDDEN_CHAR_RE = re.compile(r"[\x00-\x20\x7f\\]|\s")
_BAD_ESCAPE_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_ESCAPE_RE = re.compile(r"%[0-9A-Fa-f]{2}")
# RFC 3986 sub-delims plus ":" and "@" are legal in path segments; "%" keeps
# existing escapes intact.
_PATH_SAFE = "/%!$&'()*+,;=:@"
_FRAGMENT_SAFE = _PATH_SAFE + "?"


class UrlSanitizeError(ValueError):
    """Raised when a URL or policy fails validation."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules applied by :func:`sanitize_url`.

    ``allowed_hosts`` of ``None`` accepts any host; otherwise it must be a
    non-empty collection of host names, IP literals or ``*.suffix`` wildcards
    (a wildcard matches subdomains only, not the suffix itself).  Entries are
    normalized, deduplicated and sorted.
    """

    allowed_hosts: tuple[str, ...] | None = None
    allowed_schemes: tuple[str, ...] = SUPPORTED_SCHEMES
    reject_private: bool = True
    sort_query: bool = True
    keep_fragment: bool = False
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        for name in ("reject_private", "sort_query", "keep_fragment"):
            if not isinstance(getattr(self, name), bool):
                raise UrlSanitizeError(f"{name} must be a bool")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int) or self.max_length < 1:
            raise UrlSanitizeError("max_length must be a positive int")
        object.__setattr__(self, "allowed_schemes", _normalize_schemes(self.allowed_schemes))
        if self.allowed_hosts is not None:
            object.__setattr__(self, "allowed_hosts", _normalize_allowlist(self.allowed_hosts))

    def host_allowed(self, host: str) -> bool:
        """Return whether the normalized ``host`` matches the allowlist."""
        if self.allowed_hosts is None:
            return True
        for entry in self.allowed_hosts:
            if entry.startswith("*."):
                if host.endswith(entry[1:]):
                    return True
            elif host == entry:
                return True
        return False


@dataclass(frozen=True)
class SanitizedUrl:
    """A validated URL and its normalized components.

    ``host`` is IDNA-encoded and lowercased; IPv6 hosts are compressed and
    stored without brackets.  ``port`` is ``None`` when it is the scheme default.
    """

    url: str
    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]
    fragment: str


def is_public_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return whether ``address`` is globally routable unicast.

    IPv4-mapped and 6to4/Teredo-embedded addresses are judged by the IPv4
    address they carry.
    """
    if isinstance(address, ipaddress.IPv6Address):
        embedded = address.ipv4_mapped or address.sixtofour or (address.teredo[1] if address.teredo else None)
        if embedded is not None:
            return is_public_ip(embedded)
    return address.is_global and not address.is_multicast


def sanitize_url(url: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Validate ``url`` against ``policy`` and return its normalized form."""
    policy = SanitizePolicy() if policy is None else policy
    if not isinstance(policy, SanitizePolicy):
        raise UrlSanitizeError("policy must be a SanitizePolicy")
    if not isinstance(url, str):
        raise UrlSanitizeError(f"url must be a str, not {type(url).__name__}")
    if not url:
        raise UrlSanitizeError("url is empty")
    if len(url) > policy.max_length:
        raise UrlSanitizeError(f"url is longer than {policy.max_length} characters")
    if _FORBIDDEN_CHAR_RE.search(url):
        raise UrlSanitizeError("url contains whitespace, control characters or backslashes")
    if _BAD_ESCAPE_RE.search(url):
        raise UrlSanitizeError("url contains a malformed percent escape")

    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise UrlSanitizeError(f"url is malformed: {exc}") from None

    scheme = parts.scheme.lower()
    if scheme not in policy.allowed_schemes:
        raise UrlSanitizeError(f"scheme {scheme!r} is not allowed" if scheme else "url has no scheme")
    if not parts.netloc:
        raise UrlSanitizeError("url has no host")
    if "@" in parts.netloc:
        raise UrlSanitizeError("url must not contain credentials")

    host, address = _parse_host(parts)
    if policy.reject_private:
        if address is not None and not is_public_ip(address):
            raise UrlSanitizeError(f"host {host!r} is not a public address")
        if host == "localhost" or host.endswith(".localhost"):
            raise UrlSanitizeError(f"host {host!r} is a local name")
    if not policy.host_allowed(host):
        raise UrlSanitizeError(f"host {host!r} is not in the allowlist")

    port = _parse_port(parts, scheme)
    path = _normalize_path(parts.path)
    query = _parse_query(parts.query, policy.sort_query)
    fragment = _normalize_escapes(quote(parts.fragment, safe=_FRAGMENT_SAFE)) if policy.keep_fragment else ""

    netloc = f"[{host}]" if isinstance(address, ipaddress.IPv6Address) else host
    if port is not None:
        netloc += f":{port}"
    normalized = f"{scheme}://{netloc}{path}"
    if query:
        normalized += "?" + urlencode(query, quote_via=quote)
    if fragment:
        normalized += "#" + fragment
    return SanitizedUrl(normalized, scheme, host, port, path, query, fragment)


def sanitize_urls(urls: Iterable[str], policy: SanitizePolicy | None = None) -> tuple[SanitizedUrl, ...]:
    """Sanitize every URL in ``urls`` and return unique results sorted by URL.

    The first invalid entry raises :class:`UrlSanitizeError` naming its index.
    """
    if isinstance(urls, (str, bytes)) or not isinstance(urls, Iterable):
        raise UrlSanitizeError("urls must be an iterable of str")
    unique: dict[str, SanitizedUrl] = {}
    for index, url in enumerate(urls):
        try:
            result = sanitize_url(url, policy)
        except UrlSanitizeError as exc:
            raise UrlSanitizeError(f"urls[{index}]: {exc}") from None
        unique.setdefault(result.url, result)
    return tuple(unique[key] for key in sorted(unique))


def _normalize_schemes(schemes: object) -> tuple[str, ...]:
    if isinstance(schemes, str) or not isinstance(schemes, Iterable):
        raise UrlSanitizeError("allowed_schemes must be an iterable of str")
    normalized = set()
    for scheme in schemes:
        if not isinstance(scheme, str) or scheme.lower() not in SUPPORTED_SCHEMES:
            raise UrlSanitizeError(f"unsupported scheme {scheme!r}; expected http or https")
        normalized.add(scheme.lower())
    if not normalized:
        raise UrlSanitizeError("allowed_schemes must not be empty")
    return tuple(sorted(normalized))


def _normalize_allowlist(hosts: object) -> tuple[str, ...]:
    if isinstance(hosts, str) or not isinstance(hosts, Iterable):
        raise UrlSanitizeError("allowed_hosts must be None or an iterable of str")
    normalized = set()
    for entry in hosts:
        if not isinstance(entry, str):
            raise UrlSanitizeError(f"allowed_hosts entry {entry!r} is not a str")
        wildcard = entry.startswith("*.")
        name = entry[2:] if wildcard else entry
        try:
            address = ipaddress.ip_address(name)
        except ValueError:
            host = _normalize_hostname(name)
        else:
            if wildcard:
                raise UrlSanitizeError(f"allowed_hosts entry {entry!r} cannot wildcard an IP address")
            host = address.compressed
        normalized.add("*." + host if wildcard else host)
    if not normalized:
        raise UrlSanitizeError("allowed_hosts must not be empty; use None to allow any host")
    return tuple(sorted(normalized))


def _parse_host(parts: SplitResult) -> tuple[str, ipaddress.IPv4Address | ipaddress.IPv6Address | None]:
    """Return the normalized host and, for IP literals, its parsed address."""
    hostname = parts.hostname or ""
    if "[" in parts.netloc:
        if "%" in hostname:
            raise UrlSanitizeError("IPv6 zone identifiers are not allowed")
        try:
            address = ipaddress.IPv6Address(hostname)
        except ValueError:
            raise UrlSanitizeError(f"invalid IPv6 address {hostname!r}") from None
        return address.compressed, address
    try:
        address4 = ipaddress.IPv4Address(hostname)
    except ValueError:
        return _normalize_hostname(hostname), None
    return address4.compressed, address4


def _normalize_hostname(name: str) -> str:
    host = name.lower()
    if host.endswith("."):
        host = host[:-1]
    if not host:
        raise UrlSanitizeError("host is empty")
    if _NUMERIC_LABEL_RE.match(host.rsplit(".", 1)[-1]):
        raise UrlSanitizeError(f"host {name!r} is an ambiguous numeric address")
    if not host.isascii():
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:
            raise UrlSanitizeError(f"host {name!r} is not a valid internationalized name") from None
    if len(host) > MAX_HOST_LENGTH or not all(_LABEL_RE.match(label) for label in host.split(".")):
        raise UrlSanitizeError(f"host {name!r} is not a valid host name")
    return host


def _parse_port(parts: SplitResult, scheme: str) -> int | None:
    try:
        port = parts.port
    except ValueError:
        raise UrlSanitizeError("port must be an integer between 1 and 65535") from None
    if port == 0:
        raise UrlSanitizeError("port must be an integer between 1 and 65535")
    return None if port == DEFAULT_PORTS[scheme] else port


def _normalize_path(path: str) -> str:
    """Resolve dot segments (RFC 3986 section 5.2.4) and canonicalize escapes."""
    if not path:
        return "/"
    segments: list[str] = []
    for segment in path.split("/")[1:]:
        if segment == "..":
            if segments:
                segments.pop()
        elif segment != ".":
            segments.append(segment)
    resolved = "/" + "/".join(segments)
    if path.endswith(("/.", "/..")) and not resolved.endswith("/"):
        resolved += "/"
    return _normalize_escapes(quote(resolved, safe=_PATH_SAFE))


def _parse_query(query: str, sort: bool) -> tuple[tuple[str, str], ...]:
    try:
        pairs = parse_qsl(query, keep_blank_values=True, errors="strict")
    except UnicodeDecodeError:
        raise UrlSanitizeError("query contains percent escapes that are not valid UTF-8") from None
    return tuple(sorted(pairs) if sort else pairs)


def _normalize_escapes(text: str) -> str:
    return _ESCAPE_RE.sub(lambda match: match.group().upper(), text)
