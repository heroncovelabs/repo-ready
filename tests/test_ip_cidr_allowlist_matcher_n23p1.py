import ipaddress

import pytest

from repo_ready.ip_cidr_allowlist_matcher_n23p1 import (
    AllowlistError,
    CidrAllowlist,
    build_allowlist,
    filter_allowed,
    is_allowed,
    parse_address,
    parse_network,
)

ALLOWLIST = [
    "10.0.0.0/8",
    "192.168.1.0/24",
    "192.168.1.128/25",
    "2001:db8::/32",
    "2001:db8:abcd::/48",
]


# --- parse_address -----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("192.0.2.1", ipaddress.IPv4Address("192.0.2.1")),
        ("0.0.0.0", ipaddress.IPv4Address("0.0.0.0")),
        ("255.255.255.255", ipaddress.IPv4Address("255.255.255.255")),
        ("::1", ipaddress.IPv6Address("::1")),
        ("2001:DB8::1", ipaddress.IPv6Address("2001:db8::1")),
        ("::ffff:192.0.2.1", ipaddress.IPv6Address("::ffff:192.0.2.1")),
    ],
)
def test_parse_address_valid(value, expected):
    assert parse_address(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        " 192.0.2.1",
        "192.0.2.1 ",
        "192.0.2.1\n",
        "256.0.0.1",
        "192.0.2",
        "192.0.2.1.5",
        "010.0.0.1",
        "192.0.2.1/32",
        "fe80::1%eth0",
        "2001:db8:::1",
        "gggg::1",
        "localhost",
    ],
)
def test_parse_address_rejects_malformed_strings(value):
    with pytest.raises(AllowlistError):
        parse_address(value)


@pytest.mark.parametrize("value", [None, 3232235777, b"192.0.2.1", True, 1.5])
def test_parse_address_rejects_non_strings(value):
    with pytest.raises(AllowlistError, match="must be a str"):
        parse_address(value)


def test_allowlist_error_is_value_error():
    assert issubclass(AllowlistError, ValueError)


# --- parse_network -----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("10.0.0.0/8", "10.0.0.0/8"),
        ("0.0.0.0/0", "0.0.0.0/0"),
        ("192.0.2.1/32", "192.0.2.1/32"),
        ("2001:DB8::/32", "2001:db8::/32"),
        ("::/0", "::/0"),
        ("::1/128", "::1/128"),
    ],
)
def test_parse_network_valid(value, expected):
    assert parse_network(value).with_prefixlen == expected


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("10.0.0.0", "exactly one '/prefix'"),
        ("10.0.0.0/8/8", "exactly one '/prefix'"),
        ("10.0.0.0/", "decimal length"),
        ("10.0.0.0/+8", "decimal length"),
        ("10.0.0.0/255.0.0.0", "decimal length"),
        ("10.0.0.0/٨", "decimal length"),
        ("10.0.0.1/8", "invalid CIDR network"),
        ("10.0.0.0/33", "invalid CIDR network"),
        ("2001:db8::/129", "invalid CIDR network"),
        ("2001:db8::1/32", "invalid CIDR network"),
        ("300.0.0.0/8", "invalid CIDR network"),
        (" 10.0.0.0/8", "surrounding whitespace"),
        ("fe80::%eth0/64", "zone identifier"),
        ("", "must not be empty"),
    ],
)
def test_parse_network_rejects_invalid(value, message):
    with pytest.raises(AllowlistError, match=message):
        parse_network(value)


@pytest.mark.parametrize("value", [None, 167772160, ipaddress.ip_network("10.0.0.0/8")])
def test_parse_network_rejects_non_strings(value):
    with pytest.raises(AllowlistError, match="must be a str"):
        parse_network(value)


# --- build_allowlist ---------------------------------------------------------


def test_build_allowlist_sorts_and_deduplicates_deterministically():
    cidrs = ["2001:db8::/32", "192.168.1.0/24", "10.0.0.0/8", "10.0.0.0/16", "10.0.0.0/8"]
    expected = ["10.0.0.0/8", "10.0.0.0/16", "192.168.1.0/24", "2001:db8::/32"]
    assert build_allowlist(cidrs).to_strings() == expected
    assert build_allowlist(reversed(cidrs)).to_strings() == expected


def test_build_allowlist_canonicalizes_equivalent_spellings():
    allowlist = build_allowlist(["2001:DB8::/32", "2001:0db8:0000::/32"])
    assert allowlist.to_strings() == ["2001:db8::/32"]


def test_build_allowlist_accepts_generators_and_tuples():
    assert build_allowlist(c for c in ["10.0.0.0/8"]).to_strings() == ["10.0.0.0/8"]
    assert build_allowlist(("10.0.0.0/8",)).to_strings() == ["10.0.0.0/8"]


def test_empty_allowlist_allows_nothing():
    allowlist = build_allowlist([])
    assert allowlist.networks == ()
    assert allowlist.match("10.0.0.1") is None
    assert not allowlist.is_allowed("::1")


@pytest.mark.parametrize("cidrs", ["10.0.0.0/8", b"10.0.0.0/8"])
def test_build_allowlist_rejects_single_string(cidrs):
    with pytest.raises(AllowlistError, match="not a single string"):
        build_allowlist(cidrs)


def test_build_allowlist_rejects_non_iterable():
    with pytest.raises(AllowlistError, match="iterable of strings"):
        build_allowlist(42)


def test_build_allowlist_rejects_any_invalid_entry():
    with pytest.raises(AllowlistError, match="10.0.0.1/8"):
        build_allowlist(["192.168.0.0/16", "10.0.0.1/8"])


def test_allowlist_is_immutable():
    allowlist = build_allowlist(ALLOWLIST)
    assert isinstance(allowlist, CidrAllowlist)
    with pytest.raises(AttributeError):
        allowlist.networks = ()


# --- matching ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("address", "expected"),
    [
        ("10.0.0.0", "10.0.0.0/8"),
        ("10.255.255.255", "10.0.0.0/8"),
        ("192.168.1.1", "192.168.1.0/24"),
        ("192.168.1.127", "192.168.1.0/24"),
        ("192.168.1.128", "192.168.1.128/25"),
        ("192.168.1.255", "192.168.1.128/25"),
        ("2001:db8::1", "2001:db8::/32"),
        ("2001:db8:abcd:1::1", "2001:db8:abcd::/48"),
        ("2001:db8:ffff:ffff:ffff:ffff:ffff:ffff", "2001:db8::/32"),
    ],
)
def test_match_returns_most_specific_network(address, expected):
    match = build_allowlist(ALLOWLIST).match(address)
    assert match is not None
    assert match.with_prefixlen == expected


@pytest.mark.parametrize(
    "address",
    ["11.0.0.0", "9.255.255.255", "192.168.2.1", "2001:db9::1", "2001:db7:ffff::1", "::1"],
)
def test_match_returns_none_outside_allowlist(address):
    allowlist = build_allowlist(ALLOWLIST)
    assert allowlist.match(address) is None
    assert not allowlist.is_allowed(address)


def test_versions_never_cross_match():
    assert not is_allowed("::", ["0.0.0.0/0"])
    assert not is_allowed("0.0.0.0", ["::/0"])
    assert is_allowed("203.0.113.9", ["0.0.0.0/0"])
    assert is_allowed("2001:db8::9", ["::/0"])


def test_ipv4_mapped_ipv6_matches_ipv4_rules():
    allowlist = build_allowlist(["192.168.1.0/24"])
    assert allowlist.is_allowed("::ffff:192.168.1.10")
    assert not allowlist.is_allowed("::ffff:192.168.2.10")
    assert not build_allowlist(["::ffff:0:0/96"]).is_allowed("::ffff:192.168.1.10")


def test_single_host_networks():
    assert is_allowed("192.0.2.7", ["192.0.2.7/32"])
    assert not is_allowed("192.0.2.8", ["192.0.2.7/32"])
    assert is_allowed("2001:db8::7", ["2001:db8::7/128"])
    assert not is_allowed("2001:db8::8", ["2001:db8::7/128"])


@pytest.mark.parametrize("address", ["10.0.0.256", " 10.0.0.1", "fe80::1%eth0", "", None])
def test_match_rejects_invalid_addresses(address):
    with pytest.raises(AllowlistError):
        build_allowlist(ALLOWLIST).match(address)


def test_is_allowed_validates_cidrs_even_for_matching_address():
    with pytest.raises(AllowlistError):
        is_allowed("10.0.0.1", ["10.0.0.0/8", "bogus"])


# --- filter_allowed ----------------------------------------------------------


def test_filter_allowed_preserves_input_order_and_duplicates():
    addresses = ["2001:db8::1", "8.8.8.8", "10.1.2.3", "192.168.1.200", "10.1.2.3"]
    assert filter_allowed(addresses, ALLOWLIST) == [
        "2001:db8::1",
        "10.1.2.3",
        "192.168.1.200",
        "10.1.2.3",
    ]


def test_filter_allowed_empty_inputs():
    assert filter_allowed([], ALLOWLIST) == []
    assert filter_allowed(["10.0.0.1"], []) == []


def test_filter_allowed_rejects_invalid_address():
    with pytest.raises(AllowlistError, match="invalid IP address"):
        filter_allowed(["10.0.0.1", "not-an-ip"], ALLOWLIST)


def test_filter_allowed_rejects_single_string():
    with pytest.raises(AllowlistError, match="not a single string"):
        filter_allowed("10.0.0.1", ALLOWLIST)
