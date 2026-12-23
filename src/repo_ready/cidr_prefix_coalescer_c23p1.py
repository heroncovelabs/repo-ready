"""Merge adjacent and overlapping IPv4/IPv6 CIDR networks into a minimal prefix list.

``coalesce_cidrs`` accepts CIDR strings (or ``ipaddress`` network objects),
merges every overlapping or directly adjacent range of the same IP version,
and returns the smallest list of canonical CIDR strings that covers exactly
the same addresses.  IPv4 results come first, then IPv6; within each version
the output is sorted by network address and then by prefix length.

Host bits in an input network are cleared (``10.0.0.1/8`` becomes
``10.0.0.0/8``).  Malformed strings raise :class:`ValueError` and values of
any other type raise :class:`TypeError`.  Only the standard library is used.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable

__all__ = ["coalesce_cidrs"]

Network = ipaddress.IPv4Network | ipaddress.IPv6Network


def _to_network(item: object) -> Network:
    """Return ``item`` as a canonical network object or raise on bad input."""
    if isinstance(item, (ipaddress.IPv4Network, ipaddress.IPv6Network)):
        return item
    if not isinstance(item, str):
        raise TypeError(
            f"CIDR network must be a str or ipaddress network, not {type(item).__name__}"
        )
    try:
        return ipaddress.ip_network(item, strict=False)
    except ValueError as exc:
        raise ValueError(f"invalid CIDR network: {item!r}") from exc


def _coalesce_version(networks: list[Network]) -> list[str]:
    """Coalesce networks that all share one IP version."""
    if not networks:
        return []
    address_cls = type(networks[0].network_address)
    ranges = sorted(
        (int(net.network_address), int(net.broadcast_address)) for net in networks
    )
    merged: list[list[int]] = []
    for start, end in ranges:
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    result: list[str] = []
    for start, end in merged:
        first = address_cls(start)
        last = address_cls(end)
        result.extend(
            str(net) for net in ipaddress.summarize_address_range(first, last)
        )
    return result


def coalesce_cidrs(networks: Iterable[str | Network]) -> list[str]:
    """Return the minimal sorted canonical CIDR list covering ``networks``.

    Overlapping and adjacent networks of the same version are merged.  The
    result lists IPv4 networks first, then IPv6 networks, each sorted by
    address and prefix length.  An empty input yields an empty list.

    Raises:
        ValueError: if a string is not a valid IPv4 or IPv6 network.
        TypeError: if an item is neither a string nor an ipaddress network.
    """
    v4: list[Network] = []
    v6: list[Network] = []
    for item in networks:
        net = _to_network(item)
        if net.version == 4:
            v4.append(net)
        else:
            v6.append(net)
    return _coalesce_version(v4) + _coalesce_version(v6)
