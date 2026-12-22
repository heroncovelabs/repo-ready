"""Match IPv4/IPv6 addresses against CIDR allowlists.

An :class:`Allowlist` is built from CIDR strings (``"10.0.0.0/8"``,
``"2001:db8::/32"``) or bare addresses (``"192.0.2.1"``, treated as a
``/32`` or ``/128``).  :meth:`Allowlist.contains` reports whether a single
address is covered, :meth:`Allowlist.match` returns the covering entries for
one address and :meth:`Allowlist.filter` keeps the addresses that are
allowed.

Input handling is strict and deterministic:

* allowlist entries must be ``str`` (or :class:`ipaddress.IPv4Network` /
  :class:`ipaddress.IPv6Network`); anything else raises
  :class:`AllowlistError`;
* malformed CIDR strings, host bits set in a network (``"10.0.0.1/8"``),
  zone ids (``"fe80::1%eth0"``) and non-string addresses raise
  :class:`AllowlistError` instead of being silently coerced;
* entries are de-duplicated and sorted (IPv4 before IPv6, then by network
  address and prefix length), so results never depend on input order.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "Allowlist",
    "AllowlistError",
    "MatchResult",
    "Network",
    "build_allowlist",
    "filter_allowed",
    "is_allowed",
    "match_address",
    "normalize_network",
    "parse_address",
]

Network = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]
Address = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


class AllowlistError(ValueError):
    """Raised for malformed allowlist entries or addresses."""


@dataclass(frozen=True)
class MatchResult:
    """Outcome of matching one address against an allowlist.

    ``address`` is the normalized textual form of the queried address,
    ``version`` is ``4`` or ``6``, ``allowed`` is true when at least one
    entry covers the address and ``matched`` holds the covering entries as
    sorted CIDR strings (empty when not allowed).
    """

    address: str
    version: int
    allowed: bool
    matched: tuple[str, ...]

    def describe(self) -> str:
        if not self.allowed:
            return f"{self.address} (IPv{self.version}) not allowed"
        return f"{self.address} (IPv{self.version}) allowed by {', '.join(self.matched)}"


def _coerce_network(value: object) -> Network:
    """Return ``value`` as a strict network object or raise AllowlistError."""
    if isinstance(value, (ipaddress.IPv4Network, ipaddress.IPv6Network)):
        return value
    if not isinstance(value, str):
        raise AllowlistError(
            f"allowlist entry must be a string, got {type(value).__name__}"
        )
    text = value.strip()
    if not text:
        raise AllowlistError("allowlist entry must be a non-empty string")
    if "%" in text:
        raise AllowlistError(f"zone ids are not allowed: {value!r}")
    try:
        return ipaddress.ip_network(text, strict=True)
    except ValueError as exc:
        raise AllowlistError(f"invalid CIDR entry {value!r}: {exc}") from None


def normalize_network(value: object) -> Network:
    """Return ``value`` as a strict :mod:`ipaddress` network object.

    Accepts CIDR strings, bare addresses and existing network objects.
    Raises :class:`AllowlistError` for anything malformed, including
    networks with host bits set.
    """
    return _coerce_network(value)


def parse_address(value: object) -> Address:
    """Return ``value`` as an :mod:`ipaddress` address object.

    Raises :class:`AllowlistError` for non-strings, empty strings, zone ids
    and anything :func:`ipaddress.ip_address` rejects.
    """
    if isinstance(value, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
        return value
    if not isinstance(value, str):
        raise AllowlistError(f"address must be a string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise AllowlistError("address must be a non-empty string")
    if "%" in text:
        raise AllowlistError(f"zone ids are not allowed: {value!r}")
    try:
        return ipaddress.ip_address(text)
    except ValueError as exc:
        raise AllowlistError(f"invalid address {value!r}: {exc}") from None


def _sort_key(network: Network) -> tuple[int, int, int]:
    return (network.version, int(network.network_address), network.prefixlen)


@dataclass(frozen=True)
class Allowlist:
    """An immutable, sorted set of IPv4/IPv6 CIDR networks.

    Build one with :func:`build_allowlist` or :meth:`Allowlist.from_entries`;
    the constructor itself takes already-normalized networks.
    """

    networks: tuple[Network, ...] = ()

    def __post_init__(self) -> None:
        normalized = {_coerce_network(entry) for entry in self.networks}
        object.__setattr__(
            self, "networks", tuple(sorted(normalized, key=_sort_key))
        )

    @classmethod
    def from_entries(cls, entries: Iterable[object]) -> "Allowlist":
        """Build an allowlist from CIDR strings or network objects.

        Raises :class:`AllowlistError` if ``entries`` is a bare string or
        contains an invalid entry.
        """
        if isinstance(entries, (str, bytes)):
            raise AllowlistError("entries must be an iterable of CIDR strings")
        try:
            items = tuple(entries)
        except TypeError:
            raise AllowlistError("entries must be an iterable of CIDR strings") from None
        return cls(tuple(_coerce_network(item) for item in items))

    def __len__(self) -> int:
        return len(self.networks)

    def __bool__(self) -> bool:
        return bool(self.networks)

    def __iter__(self):
        return iter(self.networks)

    def cidrs(self) -> tuple[str, ...]:
        """Return the entries as sorted CIDR strings."""
        return tuple(str(network) for network in self.networks)

    def match(self, address: object) -> MatchResult:
        """Return the :class:`MatchResult` for ``address``.

        Raises :class:`AllowlistError` for an invalid address.
        """
        parsed = parse_address(address)
        matched = tuple(
            str(network)
            for network in self.networks
            if network.version == parsed.version and parsed in network
        )
        return MatchResult(
            address=str(parsed),
            version=parsed.version,
            allowed=bool(matched),
            matched=matched,
        )

    def contains(self, address: object) -> bool:
        """Return whether ``address`` is covered by any entry."""
        return self.match(address).allowed

    def filter(self, addresses: Iterable[object]) -> tuple[str, ...]:
        """Return the allowed addresses, normalized, in input order.

        Duplicates are preserved.  Raises :class:`AllowlistError` for a bare
        string argument or any invalid address.
        """
        if isinstance(addresses, (str, bytes)):
            raise AllowlistError("addresses must be an iterable of address strings")
        try:
            items = tuple(addresses)
        except TypeError:
            raise AllowlistError(
                "addresses must be an iterable of address strings"
            ) from None
        allowed: list[str] = []
        for item in items:
            result = self.match(item)
            if result.allowed:
                allowed.append(result.address)
        return tuple(allowed)

    def rejected(self, addresses: Iterable[object]) -> tuple[str, ...]:
        """Return the addresses that are not allowed, in input order."""
        if isinstance(addresses, (str, bytes)):
            raise AllowlistError("addresses must be an iterable of address strings")
        try:
            items = tuple(addresses)
        except TypeError:
            raise AllowlistError(
                "addresses must be an iterable of address strings"
            ) from None
        return tuple(
            result.address for result in map(self.match, items) if not result.allowed
        )


def build_allowlist(entries: Iterable[object]) -> Allowlist:
    """Return an :class:`Allowlist` built from ``entries``."""
    return Allowlist.from_entries(entries)


def is_allowed(entries: Iterable[object], address: object) -> bool:
    """Return whether ``address`` is covered by the allowlist ``entries``."""
    return build_allowlist(entries).contains(address)


def match_address(entries: Iterable[object], address: object) -> MatchResult:
    """Return the :class:`MatchResult` of ``address`` against ``entries``."""
    return build_allowlist(entries).match(address)


def filter_allowed(
    entries: Iterable[object], addresses: Sequence[object]
) -> tuple[str, ...]:
    """Return the addresses from ``addresses`` covered by ``entries``."""
    return build_allowlist(entries).filter(addresses)
