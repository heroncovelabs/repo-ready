"""Validate and normalize HTTP/HTTPS URLs (variant d28d-052).

``sanitize_url`` accepts a single URL string and returns a :class:`SanitizedUrl`
holding the canonical form, or raises :class:`UrlSanitizeError`.  Normalization
lowercases the scheme and host, IDNA-encodes internationalized hosts, drops
default ports, resolves ``.``/``..`` path segments, uppercases percent-escapes,
sorts query parameters and drops the fragment.  URLs carrying credentials
(``user:pass@host``) are rejected.

SSRF protection is purely syntactic: IP-literal hosts that are not globally
routable (loopback, private, link-local, reserved, ...) and ``localhost``
names are rejected unless the policy allows private targets, and ambiguous
numeric hosts such as ``2130706433`` or ``0x7f.1`` are always rejected.  No DNS
lookups are performed, so callers that fetch the URL must still pin the
resolved address.

``sanitize_many`` processes a batch, returning the sorted unique accepted URLs
and the rejected entries in input order.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

__all__ = [
    "BatchResult",
    "Rejection",
    "SanitizePolicy",
    "SanitizedUrl",
    "UrlSanitizeError",
    "sanitize_many",
    "sanitize_url",
]

DEFAULT_MAX_LENGTH = 2048
_DEFAULT_PORTS = {"http": 80, "https": 443}
_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_NUMERIC_LABEL_RE = re.compile(r"^(?:[0-9]+|0x[0-9a-f]*)$")
_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x20\x7f\\]")
_PERCENT_RE = re.compile(r"%[0-9a-fA-F]{2}")
_STRAY_PERCENT_RE = re.compile(r"%(?![0-9a-fA-F]{2})")
_PATH_SAFE = "/%:@!$&'()*+,;=-._~"
_MAX_HOST_LENGTH = 253


class UrlSanitizeError(ValueError):
    """Raised when a URL or policy fails validation."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules applied by :func:`sanitize_url`.

    ``allowed_hosts`` holds exact host names or ``*.domain`` wildcards that
    match any subdomain (but not the bare domain).  An empty allowlist accepts
    any host that passes the other checks.
    """

    allowed_hosts: tuple[str, ...] = ()
    allowed_schemes: tuple[str, ...] = ("http", "https")
    allow_private: bool = False
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        if not isinstance(self.allowed_hosts, tuple):
            raise UrlSanitizeError("allowed_hosts must be a tuple of strings")
        if not isinstance(self.allowed_schemes, tuple) or not self.allowed_schemes:
            raise UrlSanitizeError("allowed_schemes must be a non-empty tuple")
        for scheme in self.allowed_schemes:
            if scheme not in _DEFAULT_PORTS:
                raise UrlSanitizeError(f"unsupported scheme in policy: {scheme!r}")
        if not isinstance(self.allow_private, bool):
            raise UrlSanitizeError("allow_private must be a bool")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int) or self.max_length < 1:
            raise UrlSanitizeError("max_length must be a positive integer")
        normalized = tuple(sorted({_normalize_allow_entry(entry) for entry in self.allowed_hosts}))
        object.__setattr__(self, "allowed_hosts", normalized)

    def host_allowed(self, host: str) -> bool:
        """Return whether the normalized ``host`` matches the allowlist."""
        if not self.allowed_hosts:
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
    """A validated URL split into its normalized components."""

    url: str
    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Rejection:
    """A batch entry that failed validation."""

    index: int
    value: str
    reason: str


@dataclass(frozen=True)
class BatchResult:
    """Outcome of :func:`sanitize_many`."""

    accepted: tuple[str, ...]
    rejected: tuple[Rejection, ...]


def sanitize_url(url: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Validate ``url`` against ``policy`` and return its canonical form."""
    if policy is None:
        policy = SanitizePolicy()
    elif not isinstance(policy, SanitizePolicy):
        raise TypeError("policy must be a SanitizePolicy")
    if not isinstance(url, str):
        raise TypeError("url must be a string")
    url = url.strip()
    if not url:
        raise UrlSanitizeError("url is empty")
    if len(url) > policy.max_length:
        raise UrlSanitizeError(f"url exceeds {policy.max_length} characters")
    if _FORBIDDEN_CHARS_RE.search(url):
        raise UrlSanitizeError("url contains whitespace, control characters or backslashes")

    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise UrlSanitizeError(f"malformed url: {exc}") from None

    scheme = parts.scheme.lower()
    if scheme not in policy.allowed_schemes:
        raise UrlSanitizeError(f"scheme not allowed: {scheme or '(none)'}")
    if "@" in parts.netloc:
        raise UrlSanitizeError("credentials in url are not allowed")
    if not parts.hostname:
        raise UrlSanitizeError("url has no host")
    if port == 0:
        raise UrlSanitizeError("port 0 is not allowed")

    host, address = _normalize_host(parts.hostname)
    if not policy.allow_private:
        _reject_private(host, address)
    if not policy.host_allowed(host):
        raise UrlSanitizeError(f"host not in allowlist: {host}")

    if port == _DEFAULT_PORTS[scheme]:
        port = None
    path = _normalize_path(parts.path)
    query = tuple(sorted(parse_qsl(parts.query, keep_blank_values=True)))

    netloc = f"[{host}]" if isinstance(address, ipaddress.IPv6Address) else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    canonical = f"{scheme}://{netloc}{path}"
    if query:
        canonical = f"{canonical}?{urlencode(query, quote_via=quote)}"
    return SanitizedUrl(url=canonical, scheme=scheme, host=host, port=port, path=path, query=query)


def sanitize_many(urls: Iterable[object], policy: SanitizePolicy | None = None) -> BatchResult:
    """Sanitize every entry in ``urls`` without raising on bad entries.

    Accepted URLs are deduplicated and sorted; rejections keep input order.
    """
    if isinstance(urls, (str, bytes)):
        raise TypeError("urls must be an iterable of strings, not a single string")
    accepted: set[str] = set()
    rejected: list[Rejection] = []
    for index, value in enumerate(urls):
        if not isinstance(value, str):
            rejected.append(Rejection(index, repr(value), "url must be a string"))
            continue
        try:
            accepted.add(sanitize_url(value, policy).url)
        except UrlSanitizeError as exc:
            rejected.append(Rejection(index, value, str(exc)))
    return BatchResult(accepted=tuple(sorted(accepted)), rejected=tuple(rejected))


def _normalize_host(raw: str) -> tuple[str, ipaddress.IPv4Address | ipaddress.IPv6Address | None]:
    """Return the canonical host and its IP address when it is a literal."""
    host = raw.lower()
    if ":" in host:
        try:
            address = ipaddress.IPv6Address(host)
        except ValueError:
            raise UrlSanitizeError(f"invalid IPv6 host: {raw}") from None
        return address.compressed, address
    host = host.removesuffix(".")
    labels = host.split(".")
    if _NUMERIC_LABEL_RE.match(labels[-1]):
        try:
            address = ipaddress.IPv4Address(host)
        except ValueError:
            raise UrlSanitizeError(f"ambiguous numeric host: {raw}") from None
        return str(address), address
    return _encode_hostname(host, raw), None


def _encode_hostname(host: str, raw: str) -> str:
    try:
        ascii_host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UrlSanitizeError(f"invalid host: {raw}") from None
    if len(ascii_host) > _MAX_HOST_LENGTH:
        raise UrlSanitizeError(f"host exceeds {_MAX_HOST_LENGTH} characters")
    if not all(_LABEL_RE.match(label) for label in ascii_host.split(".")):
        raise UrlSanitizeError(f"invalid host: {raw}")
    return ascii_host


def _reject_private(host: str, address: ipaddress.IPv4Address | ipaddress.IPv6Address | None) -> None:
    if address is None:
        if host == "localhost" or host.endswith(".localhost"):
            raise UrlSanitizeError(f"private host not allowed: {host}")
        return
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if not address.is_global or address.is_multicast:
        raise UrlSanitizeError(f"private address not allowed: {address}")


def _normalize_allow_entry(entry: object) -> str:
    if not isinstance(entry, str) or not entry.strip():
        raise UrlSanitizeError(f"invalid allowlist entry: {entry!r}")
    text = entry.strip().lower()
    wildcard = text.startswith("*.")
    host = _encode_hostname(text[2:] if wildcard else text, entry)
    return f"*.{host}" if wildcard else host


def _normalize_path(path: str) -> str:
    output: list[str] = []
    segments = path.split("/")
    for segment in segments[1:] if path.startswith("/") else segments:
        if segment == "..":
            if output:
                output.pop()
        elif segment != ".":
            output.append(segment)
    if segments[-1] in (".", ".."):
        output.append("")
    normalized = "/" + "/".join(output)
    normalized = _STRAY_PERCENT_RE.sub("%25", quote(normalized, safe=_PATH_SAFE))
    return _PERCENT_RE.sub(lambda match: match.group(0).upper(), normalized)
