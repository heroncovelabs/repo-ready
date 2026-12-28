"""Validate and normalize HTTP(S) URLs before they are fetched or stored.

:func:`sanitize_url` parses one URL under a :class:`SanitizePolicy` and returns
a :class:`SanitizedUrl` in canonical form, or raises :class:`UrlSanitizeError`.
Normalization lowercases the scheme and host, converts internationalized
hosts to IDNA, drops default ports, resolves ``.`` and ``..`` path segments,
upper-cases percent escapes, sorts query parameters and drops the fragment.

To guard against server-side request forgery the sanitizer rejects embedded
credentials, ``localhost`` names, ambiguous numeric hosts such as
``2130706433`` or ``0x7f.1`` and every IP literal that is not globally
routable (loopback, private, link-local, reserved, IPv4-mapped forms, ...),
unless the policy sets ``allow_private``.  Host names are not resolved, so
DNS-based rebinding must still be handled by the fetching layer.

:func:`sanitize_many` processes a batch and reports accepted URLs sorted and
de-duplicated, with rejections listed in input order.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

DEFAULT_PORTS = {"http": 80, "https": 443}
DEFAULT_MAX_LENGTH = 2048

_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)$")
_PERCENT_RE = re.compile(r"%[0-9a-fA-F]{2}")
_BAD_PERCENT_RE = re.compile(r"%(?![0-9a-fA-F]{2})")
_UNSAFE_CHARS_RE = re.compile(r"[\x00-\x20\x7f\\]")
_PATH_SAFE = "/%:@!$&'()*+,;=-._~"
_MAX_HOST_LENGTH = 253


class UrlSanitizeError(ValueError):
    """Raised for URLs or policies that fail validation."""


@dataclass(frozen=True)
class SanitizePolicy:
    """Rules applied by :func:`sanitize_url`.

    ``allowed_hosts`` lists exact host names or ``*.domain`` wildcards that
    match any subdomain (but not ``domain`` itself); an empty allowlist
    accepts every host.  Entries are normalized to a sorted, de-duplicated
    tuple of lowercase names at construction time.
    """

    allowed_hosts: tuple[str, ...] = ()
    allowed_schemes: tuple[str, ...] = ("http", "https")
    allow_private: bool = False
    sort_query: bool = True
    keep_fragment: bool = False
    max_length: int = DEFAULT_MAX_LENGTH

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed_hosts", _normalize_allowlist(self.allowed_hosts))
        object.__setattr__(self, "allowed_schemes", _normalize_schemes(self.allowed_schemes))
        for name in ("allow_private", "sort_query", "keep_fragment"):
            if not isinstance(getattr(self, name), bool):
                raise UrlSanitizeError(f"{name} must be a bool")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int) or self.max_length < 1:
            raise UrlSanitizeError("max_length must be a positive int")

    def host_allowed(self, host: str) -> bool:
        """Return whether normalized ``host`` matches the allowlist."""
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
    """A URL in canonical form; ``port`` is ``None`` for the scheme default."""

    scheme: str
    host: str
    port: int | None
    path: str
    query: tuple[tuple[str, str], ...]
    fragment: str = ""

    @property
    def url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        netloc = host if self.port is None else f"{host}:{self.port}"
        text = f"{self.scheme}://{netloc}{self.path}"
        if self.query:
            text += "?" + urlencode(self.query, quote_via=quote, safe="")
        if self.fragment:
            text += "#" + self.fragment
        return text

    def __str__(self) -> str:
        return self.url


@dataclass(frozen=True)
class Rejection:
    """An input from :func:`sanitize_many` that failed validation."""

    index: int
    value: str
    reason: str


@dataclass(frozen=True)
class SanitizeReport:
    """Result of :func:`sanitize_many`."""

    accepted: tuple[str, ...]
    rejected: tuple[Rejection, ...]


def sanitize_url(url: str, policy: SanitizePolicy | None = None) -> SanitizedUrl:
    """Validate ``url`` against ``policy`` and return its canonical form."""
    policy = SanitizePolicy() if policy is None else policy
    if not isinstance(policy, SanitizePolicy):
        raise TypeError("policy must be a SanitizePolicy")
    if not isinstance(url, str):
        raise TypeError("url must be a string")
    text = url.strip()
    if not text:
        raise UrlSanitizeError("url must not be empty")
    if len(text) > policy.max_length:
        raise UrlSanitizeError(f"url exceeds {policy.max_length} characters")
    if _UNSAFE_CHARS_RE.search(text):
        raise UrlSanitizeError("url contains whitespace, control characters or backslashes")
    if _BAD_PERCENT_RE.search(text):
        raise UrlSanitizeError("url contains a malformed percent escape")

    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError as exc:
        raise UrlSanitizeError(f"malformed url: {exc}") from None

    scheme = parts.scheme.lower()
    if scheme not in policy.allowed_schemes:
        raise UrlSanitizeError(f"scheme {scheme!r} is not allowed" if scheme else "url has no scheme")
    if "@" in parts.netloc:
        raise UrlSanitizeError("url must not contain credentials")
    host = _normalize_host(parts.hostname or "")
    if not policy.allow_private:
        _reject_private(host)
    if not policy.host_allowed(host):
        raise UrlSanitizeError(f"host {host!r} is not in the allowlist")
    if port == 0:
        raise UrlSanitizeError("port must be between 1 and 65535")
    if port == DEFAULT_PORTS.get(scheme):
        port = None

    pairs = tuple(parse_qsl(parts.query, keep_blank_values=True))
    return SanitizedUrl(
        scheme=scheme,
        host=host,
        port=port,
        path=_normalize_path(parts.path),
        query=tuple(sorted(pairs)) if policy.sort_query else pairs,
        fragment=_upper_escapes(quote(parts.fragment, safe=_PATH_SAFE + "?")) if policy.keep_fragment else "",
    )


def sanitize_many(urls: Iterable[str], policy: SanitizePolicy | None = None) -> SanitizeReport:
    """Sanitize every URL in ``urls`` without stopping at the first failure."""
    if isinstance(urls, (str, bytes)):
        raise TypeError("urls must be an iterable of strings, not a single string")
    accepted: set[str] = set()
    rejected: list[Rejection] = []
    for index, value in enumerate(urls):
        try:
            accepted.add(sanitize_url(value, policy).url)
        except (TypeError, UrlSanitizeError) as exc:
            shown = value if isinstance(value, str) else repr(value)
            rejected.append(Rejection(index=index, value=shown, reason=str(exc)))
    return SanitizeReport(accepted=tuple(sorted(accepted)), rejected=tuple(rejected))


def is_private_host(host: str) -> bool:
    """Return whether normalized ``host`` is local or not globally routable."""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address):
        embedded = address.ipv4_mapped or address.sixtofour
        if embedded is not None and not embedded.is_global:
            return True
    return not address.is_global or address.is_multicast


def _reject_private(host: str) -> None:
    if is_private_host(host):
        raise UrlSanitizeError(f"host {host!r} is a private or local address")


def _normalize_host(raw: str) -> str:
    host = raw.lower().rstrip(".")
    if not host:
        raise UrlSanitizeError("url has no host")
    if "%" in host:
        raise UrlSanitizeError(f"host {raw!r} must not contain escapes or zone ids")
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass
    if ":" in host:
        raise UrlSanitizeError(f"invalid host {raw!r}")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UrlSanitizeError(f"invalid host {raw!r}") from None
    labels = host.split(".")
    if len(host) > _MAX_HOST_LENGTH or not all(_LABEL_RE.match(label) for label in labels):
        raise UrlSanitizeError(f"invalid host {raw!r}")
    if _NUMERIC_LABEL_RE.match(labels[-1]):
        raise UrlSanitizeError(f"ambiguous numeric host {raw!r}")
    return host


def _normalize_path(path: str) -> str:
    output: list[str] = []
    segments = path.split("/")[1:] if path.startswith("/") else path.split("/")
    for segment in segments:
        if segment == "..":
            if output:
                output.pop()
        elif segment != ".":
            output.append(segment)
    if segments and segments[-1] in (".", ".."):
        output.append("")
    return _upper_escapes(quote("/" + "/".join(output), safe=_PATH_SAFE))


def _upper_escapes(text: str) -> str:
    return _PERCENT_RE.sub(lambda match: match.group(0).upper(), text)


def _normalize_allowlist(entries: Iterable[str]) -> tuple[str, ...]:
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
        raise UrlSanitizeError("allowed_hosts must be an iterable of strings")
    normalized: set[str] = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise UrlSanitizeError("allowed_hosts entries must be strings")
        wildcard = entry.startswith("*.")
        name = _normalize_host(entry[2:] if wildcard else entry.strip())
        normalized.add("*." + name if wildcard else name)
    return tuple(sorted(normalized))


def _normalize_schemes(schemes: Iterable[str]) -> tuple[str, ...]:
    if isinstance(schemes, (str, bytes)) or not isinstance(schemes, Iterable):
        raise UrlSanitizeError("allowed_schemes must be an iterable of strings")
    normalized = set()
    for scheme in schemes:
        if not isinstance(scheme, str) or scheme.lower() not in DEFAULT_PORTS:
            raise UrlSanitizeError(f"unsupported scheme {scheme!r}; use http or https")
        normalized.add(scheme.lower())
    if not normalized:
        raise UrlSanitizeError("allowed_schemes must not be empty")
    return tuple(sorted(normalized))
