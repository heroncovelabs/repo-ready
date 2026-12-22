"""Tests for :mod:`repo_ready.ip_cidr_allowlist_matcher`."""

from __future__ import annotations

import ipaddress

import pytest

from repo_ready.ip_cidr_allowlist_matcher import (
    Allowlist,
    AllowlistError,
    MatchResult,
    build_allowlist,
    filter_allowed,
    is_allowed,
    match_address,
    normalize_network,
    parse_address,
)

V4_ENTRIES = ("10.0.0.0/8", "192.168.1.0/24", "203.0.113.7/32")
V6_ENTRIES = ("2001:db8::/32", "::1/128", "fe80::/10")


# --------------------------------------------------------------------------
# Happy paths
# --------------------------------------------------------------------------


def test_ipv4_inside_network_is_allowed() -> None:
    allowlist = build_allowlist(V4_ENTRIES)
    assert allowlist.contains("10.1.2.3") is True
    assert allowlist.contains("192.168.1.255") is True
    assert allowlist.contains("203.0.113.7") is True


def test_ipv4_outside_network_is_rejected() -> None:
    allowlist = build_allowlist(V4_ENTRIES)
    assert allowlist.contains("11.0.0.1") is False
    assert allowlist.contains("192.168.2.1") is False
    assert allowlist.contains("203.0.113.8") is False


def test_ipv6_inside_network_is_allowed() -> None:
    allowlist = build_allowlist(V6_ENTRIES)
    assert allowlist.contains("2001:db8::1") is True
    assert allowlist.contains("2001:db8:ffff:ffff:ffff:ffff:ffff:ffff") is True
    assert allowlist.contains("::1") is True
    assert allowlist.contains("fe80::abcd") is True


def test_ipv6_outside_network_is_rejected() -> None:
    allowlist = build_allowlist(V6_ENTRIES)
    assert allowlist.contains("2001:db9::1") is False
    assert allowlist.contains("::2") is False
    assert allowlist.contains("fec0::1") is False


def test_mixed_family_allowlist_keeps_families_separate() -> None:
    allowlist = build_allowlist((*V4_ENTRIES, *V6_ENTRIES))
    assert allowlist.contains("10.0.0.1") is True
    assert allowlist.contains("2001:db8::1") is True
    # An IPv4 address is never matched by an IPv6 entry and vice versa.
    assert allowlist.contains("::ffff:10.0.0.1") is False
    assert allowlist.contains("0.0.0.0") is False


def test_bare_address_entry_behaves_as_single_host() -> None:
    allowlist = build_allowlist(("198.51.100.9", "2001:db8::5"))
    assert allowlist.cidrs() == ("198.51.100.9/32", "2001:db8::5/128")
    assert allowlist.contains("198.51.100.9") is True
    assert allowlist.contains("198.51.100.10") is False
    assert allowlist.contains("2001:db8::5") is True
    assert allowlist.contains("2001:db8::6") is False


def test_network_objects_are_accepted_as_entries() -> None:
    allowlist = build_allowlist(
        (ipaddress.ip_network("10.0.0.0/8"), ipaddress.ip_network("2001:db8::/32"))
    )
    assert allowlist.cidrs() == ("10.0.0.0/8", "2001:db8::/32")
    assert allowlist.contains("10.9.9.9") is True


def test_address_objects_are_accepted_as_queries() -> None:
    allowlist = build_allowlist(("10.0.0.0/8",))
    assert allowlist.contains(ipaddress.ip_address("10.1.1.1")) is True
    assert allowlist.contains(ipaddress.IPv4Address("11.1.1.1")) is False


def test_match_result_reports_covering_entries() -> None:
    allowlist = build_allowlist(("10.0.0.0/8", "10.1.0.0/16", "192.168.0.0/16"))
    result = allowlist.match("10.1.2.3")
    assert isinstance(result, MatchResult)
    assert result.address == "10.1.2.3"
    assert result.version == 4
    assert result.allowed is True
    assert result.matched == ("10.0.0.0/8", "10.1.0.0/16")
    assert result.describe() == "10.1.2.3 (IPv4) allowed by 10.0.0.0/8, 10.1.0.0/16"


def test_match_result_for_rejected_address() -> None:
    result = build_allowlist(("10.0.0.0/8",)).match("2001:db8::1")
    assert result == MatchResult(
        address="2001:db8::1", version=6, allowed=False, matched=()
    )
    assert result.describe() == "2001:db8::1 (IPv6) not allowed"


def test_match_normalizes_address_text() -> None:
    allowlist = build_allowlist(("2001:db8::/32",))
    result = allowlist.match("  2001:0DB8:0000:0000:0000:0000:0000:0001  ")
    assert result.address == "2001:db8::1"
    assert result.allowed is True


def test_filter_keeps_input_order_and_duplicates() -> None:
    allowlist = build_allowlist(("10.0.0.0/8", "2001:db8::/32"))
    addresses = ["10.0.0.1", "8.8.8.8", "2001:db8::1", "10.0.0.1", "::1"]
    assert allowlist.filter(addresses) == ("10.0.0.1", "2001:db8::1", "10.0.0.1")
    assert allowlist.rejected(addresses) == ("8.8.8.8", "::1")


def test_filter_accepts_any_iterable() -> None:
    allowlist = build_allowlist(("10.0.0.0/8",))
    assert allowlist.filter(iter(["10.0.0.1", "11.0.0.1"])) == ("10.0.0.1",)
    assert allowlist.filter([]) == ()


def test_module_level_helpers() -> None:
    assert is_allowed(("10.0.0.0/8",), "10.1.1.1") is True
    assert is_allowed(("10.0.0.0/8",), "11.1.1.1") is False
    assert match_address(("10.0.0.0/8",), "10.1.1.1").matched == ("10.0.0.0/8",)
    assert filter_allowed(("10.0.0.0/8",), ["10.0.0.1", "1.1.1.1"]) == ("10.0.0.1",)


# --------------------------------------------------------------------------
# Edge cases
# --------------------------------------------------------------------------


def test_empty_allowlist_allows_nothing() -> None:
    allowlist = build_allowlist(())
    assert len(allowlist) == 0
    assert bool(allowlist) is False
    assert allowlist.cidrs() == ()
    assert allowlist.contains("10.0.0.1") is False
    assert allowlist.contains("::1") is False


def test_entries_are_deduplicated_and_sorted() -> None:
    allowlist = build_allowlist(
        ("2001:db8::/32", "10.0.0.0/8", "10.0.0.0/8", "192.168.0.0/16", "::1/128")
    )
    assert allowlist.cidrs() == (
        "10.0.0.0/8",
        "192.168.0.0/16",
        "::1/128",
        "2001:db8::/32",
    )


def test_order_independence() -> None:
    forward = build_allowlist(("10.0.0.0/8", "192.168.0.0/16", "2001:db8::/32"))
    backward = build_allowlist(("2001:db8::/32", "192.168.0.0/16", "10.0.0.0/8"))
    assert forward == backward
    assert forward.cidrs() == backward.cidrs()


def test_allowlist_is_hashable_and_immutable() -> None:
    allowlist = build_allowlist(("10.0.0.0/8",))
    assert {allowlist: "x"}[build_allowlist(("10.0.0.0/8",))] == "x"
    with pytest.raises(Exception):
        allowlist.networks = ()  # type: ignore[misc]


def test_allowlist_constructor_normalizes_networks() -> None:
    allowlist = Allowlist((ipaddress.ip_network("10.0.0.0/8"),))
    assert allowlist.cidrs() == ("10.0.0.0/8",)


def test_default_allowlist_is_empty() -> None:
    assert Allowlist().cidrs() == ()


def test_boundary_addresses_are_inclusive() -> None:
    allowlist = build_allowlist(("192.168.1.0/24", "2001:db8::/126"))
    assert allowlist.contains("192.168.1.0") is True
    assert allowlist.contains("192.168.1.255") is True
    assert allowlist.contains("192.168.0.255") is False
    assert allowlist.contains("192.168.2.0") is False
    assert allowlist.contains("2001:db8::0") is True
    assert allowlist.contains("2001:db8::3") is True
    assert allowlist.contains("2001:db8::4") is False


def test_default_routes_match_everything_of_their_family() -> None:
    allowlist = build_allowlist(("0.0.0.0/0", "::/0"))
    assert allowlist.contains("0.0.0.0") is True
    assert allowlist.contains("255.255.255.255") is True
    assert allowlist.contains("::") is True
    assert allowlist.contains("ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff") is True


def test_ipv4_mapped_ipv6_is_not_ipv4() -> None:
    allowlist = build_allowlist(("0.0.0.0/0",))
    assert allowlist.contains("::ffff:192.0.2.1") is False


def test_parse_address_normalizes() -> None:
    assert str(parse_address(" 10.0.0.1 ")) == "10.0.0.1"
    assert str(parse_address("2001:0DB8::0001")) == "2001:db8::1"
    assert parse_address(ipaddress.ip_address("10.0.0.1")) == ipaddress.ip_address(
        "10.0.0.1"
    )


def test_normalize_network_returns_network_objects() -> None:
    network = normalize_network("10.0.0.0/8")
    assert isinstance(network, ipaddress.IPv4Network)
    assert str(network) == "10.0.0.0/8"
    assert str(normalize_network("2001:db8::/32")) == "2001:db8::/32"
    assert str(normalize_network("192.0.2.1")) == "192.0.2.1/32"


# --------------------------------------------------------------------------
# Error paths
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "entry",
    [
        "",
        "   ",
        "not-a-cidr",
        "10.0.0.0/33",
        "10.0.0.0/-1",
        "10.0.0.0/abc",
        "10.0.0.1/8",  # host bits set
        "2001:db8::1/32",  # host bits set
        "2001:db8::/129",
        "fe80::1%eth0/64",  # zone id
        "10.0.0.0/8/8",
        "300.1.1.1/8",
    ],
)
def test_invalid_allowlist_entries_raise(entry: str) -> None:
    with pytest.raises(AllowlistError):
        build_allowlist((entry,))


@pytest.mark.parametrize("entry", [None, 42, 1.5, b"10.0.0.0/8", ["10.0.0.0/8"]])
def test_non_string_allowlist_entries_raise(entry: object) -> None:
    with pytest.raises(AllowlistError):
        build_allowlist((entry,))


def test_bare_string_entries_argument_raises() -> None:
    with pytest.raises(AllowlistError):
        build_allowlist("10.0.0.0/8")  # type: ignore[arg-type]


def test_non_iterable_entries_argument_raises() -> None:
    with pytest.raises(AllowlistError):
        build_allowlist(42)  # type: ignore[arg-type]


def test_invalid_entry_error_message_names_the_entry() -> None:
    with pytest.raises(AllowlistError) as excinfo:
        build_allowlist(("10.0.0.1/8",))
    assert "10.0.0.1/8" in str(excinfo.value)


@pytest.mark.parametrize(
    "address",
    [
        "",
        "   ",
        "10.0.0",
        "10.0.0.256",
        "10.0.0.1/32",
        "2001:db8::1/64",
        "fe80::1%eth0",
        "localhost",
        "::gggg",
    ],
)
def test_invalid_addresses_raise(address: str) -> None:
    allowlist = build_allowlist(("0.0.0.0/0", "::/0"))
    with pytest.raises(AllowlistError):
        allowlist.contains(address)
    with pytest.raises(AllowlistError):
        allowlist.match(address)


@pytest.mark.parametrize("address", [None, 42, 1.5, b"10.0.0.1", ["10.0.0.1"]])
def test_non_string_addresses_raise(address: object) -> None:
    allowlist = build_allowlist(("0.0.0.0/0",))
    with pytest.raises(AllowlistError):
        allowlist.contains(address)


def test_parse_address_rejects_invalid_input() -> None:
    with pytest.raises(AllowlistError):
        parse_address("10.0.0.256")
    with pytest.raises(AllowlistError):
        parse_address(None)  # type: ignore[arg-type]


def test_normalize_network_rejects_host_bits() -> None:
    with pytest.raises(AllowlistError):
        normalize_network("10.0.0.1/8")


def test_filter_rejects_bare_string_argument() -> None:
    allowlist = build_allowlist(("10.0.0.0/8",))
    with pytest.raises(AllowlistError):
        allowlist.filter("10.0.0.1")  # type: ignore[arg-type]
    with pytest.raises(AllowlistError):
        allowlist.rejected("10.0.0.1")  # type: ignore[arg-type]


def test_filter_rejects_non_iterable_argument() -> None:
    allowlist = build_allowlist(("10.0.0.0/8",))
    with pytest.raises(AllowlistError):
        allowlist.filter(42)  # type: ignore[arg-type]


def test_filter_propagates_invalid_address() -> None:
    allowlist = build_allowlist(("10.0.0.0/8",))
    with pytest.raises(AllowlistError):
        allowlist.filter(["10.0.0.1", "bogus"])


def test_allowlist_error_is_a_value_error() -> None:
    assert issubclass(AllowlistError, ValueError)


def test_module_level_helpers_validate_entries() -> None:
    with pytest.raises(AllowlistError):
        is_allowed(("10.0.0.1/8",), "10.0.0.1")
    with pytest.raises(AllowlistError):
        match_address(("10.0.0.0/8",), "bogus")
    with pytest.raises(AllowlistError):
        filter_allowed(("10.0.0.0/8",), ["bogus"])


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------


def test_repeated_calls_are_deterministic() -> None:
    entries = ("2001:db8::/32", "10.0.0.0/8", "192.168.0.0/16")
    first = build_allowlist(entries)
    second = build_allowlist(reversed(entries))
    assert first.cidrs() == second.cidrs()
    assert first.match("10.1.1.1") == second.match("10.1.1.1")
    assert first.filter(["10.1.1.1", "2001:db8::1"]) == second.filter(
        ["10.1.1.1", "2001:db8::1"]
    )
