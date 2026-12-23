"""Match IPv4 and IPv6 addresses against CIDR allowlists, rejecting bad input.

Input is accepted only as ``str`` and is never trimmed, coerced or repaired:

* An address is a dotted-quad IPv4 address without leading zeros, or an IPv6
  address in any RFC 4291 text form.
* A CIDR entry is ``address/prefix`` with a mandatory decimal prefix length
  (no leading zeros, netmasks or hostmasks) and no host bits set.
* IPv6 zone identifiers (``%eth0``) are rejected.

Address families never match each other.  In particular an IPv4-mapped IPv6
address such as ``::ffff:10.0.0.1`` is an IPv6 address and is not matched by an
IPv4 entry.  An empty allowlist allows nothing, and a single invalid entry
rejects the whole allowlist.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable
from dataclasses import dataclass

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


class IPAllowlistError(ValueError):
    """Raised for a malformed address, CIDR entry or allowlist."""


def parse_address(value: str) -> IPAddress:
    """Return ``value`` as an address or raise :class:`IPAllowlistError`."""
    # ``ipaddress`` also accepts integers and packed bytes, so check the type.
    if not isinstance(value, str):
        raise IPAllowlistError(
            f"IP address must be a string, got {type(value).__name__}"
        )
    if "%" in value:
        raise IPAllowlistError(f"IPv6 zone identifiers are not allowed: {value!r}")
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        raise IPAllowlistError(f"invalid IP address: {value!r}") from None


def parse_network(value: str) -> IPNetwork:
    """Return ``value`` as a CIDR network or raise :class:`IPAllowlistError`."""
    if not isinstance(value, str):
        raise IPAllowlistError(
            f"CIDR entry must be a string, got {type(value).__name__}"
        )
    address_text, separator, prefix_text = value.partition("/")
    if not separator:
        raise IPAllowlistError(f"CIDR entry requires a prefix length: {value!r}")
    address = parse_address(address_text)
    # Compare against the canonical decimal spellings so that signs, spaces,
    # leading zeros, netmasks and non-ASCII digits are all rejected.
    if prefix_text not in map(str, range(address.max_prefixlen + 1)):
        raise IPAllowlistError(f"invalid prefix length in CIDR entry: {value!r}")
    try:
        return ipaddress.ip_network((address, int(prefix_text)))
    except ValueError:
        raise IPAllowlistError(f"CIDR entry has host bits set: {value!r}") from None


@dataclass(frozen=True)
class CidrAllowlist:
    """An immutable set of allowed CIDR networks.

    Construct it from an iterable of CIDR strings.  ``networks`` holds the
    parsed entries, de-duplicated and sorted by family (IPv4 first), network
    address and prefix length.
    """

    networks: tuple[IPNetwork, ...] = ()

    def __post_init__(self) -> None:
        entries = self.networks
        if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
            raise IPAllowlistError("allowlist must be an iterable of CIDR strings")
        parsed = {parse_network(entry) for entry in entries}
        ordered = sorted(
            parsed,
            key=lambda net: (net.version, int(net.network_address), net.prefixlen),
        )
        object.__setattr__(self, "networks", tuple(ordered))

    def match(self, address: str) -> IPNetwork | None:
        """Return the most specific network containing ``address``, or ``None``.

        Raises :class:`IPAllowlistError` if ``address`` is invalid, so that bad
        input is never mistaken for an ordinary non-match.
        """
        parsed = parse_address(address)
        return max(
            (net for net in self.networks if parsed in net),
            key=lambda net: net.prefixlen,
            default=None,
        )

    def allows(self, address: str) -> bool:
        """Return whether any entry contains ``address``."""
        return self.match(address) is not None


def is_allowed(address: str, allowlist: Iterable[str]) -> bool:
    """Return whether ``address`` falls within any CIDR string in ``allowlist``."""
    return CidrAllowlist(allowlist).allows(address)
