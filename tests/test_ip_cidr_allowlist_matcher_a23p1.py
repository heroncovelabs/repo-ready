import dataclasses
import ipaddress
import unittest

from repo_ready.ip_cidr_allowlist_matcher_a23p1 import (
    CidrAllowlist,
    IPAllowlistError,
    is_allowed,
    parse_address,
    parse_network,
)


class TestParseAddress(unittest.TestCase):
    def test_valid_addresses(self) -> None:
        for text in ("0.0.0.0", "255.255.255.255", "::", "2001:DB8::1", "::ffff:10.0.0.1"):
            with self.subTest(text=text):
                self.assertEqual(parse_address(text), ipaddress.ip_address(text))

    def test_invalid_strings(self) -> None:
        invalid = (
            "",
            " 10.0.0.1",
            "10.0.0.1 ",
            "10.0.0.1\n",
            "10.0.0",
            "10.0.0.256",
            "010.0.0.1",
            "0x0a.0.0.1",
            "10.0.0.1/32",
            "10.0.0.1:80",
            "[::1]",
            "::1::",
            "fe80::1%eth0",
            "example.com",
        )
        for text in invalid:
            with self.subTest(text=text):
                with self.assertRaises(IPAllowlistError):
                    parse_address(text)

    def test_non_strings_are_not_coerced(self) -> None:
        for value in (None, 1, True, b"\x0a\x00\x00\x01", ipaddress.ip_address("10.0.0.1")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(IPAllowlistError, "must be a string"):
                    parse_address(value)


class TestParseNetwork(unittest.TestCase):
    def test_valid_networks(self) -> None:
        for text in ("0.0.0.0/0", "10.0.0.0/8", "10.1.2.3/32", "::/0", "2001:db8::/32", "::1/128"):
            with self.subTest(text=text):
                self.assertEqual(parse_network(text), ipaddress.ip_network(text))

    def test_invalid_entries(self) -> None:
        invalid = (
            "",
            "/8",
            "10.0.0.0",
            "::1",
            "10.0.0.0/",
            "10.0.0.0/33",
            "2001:db8::/129",
            "10.0.0.0/-1",
            "10.0.0.0/+8",
            "10.0.0.0/08",
            "10.0.0.0/ 8",
            "10.0.0.0/8 ",
            " 10.0.0.0/8",
            "10.0.0.0/8/8",
            "10.0.0.0/255.0.0.0",
            "10.0.0.0/0.255.255.255",
            "10.0.0.0/\u0668",
            "010.0.0.0/8",
            "fe80::%eth0/64",
        )
        for text in invalid:
            with self.subTest(text=text):
                with self.assertRaises(IPAllowlistError):
                    parse_network(text)

    def test_host_bits_rejected(self) -> None:
        for text in ("10.0.0.1/8", "2001:db8::1/32", "128.0.0.0/0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(IPAllowlistError, "host bits"):
                    parse_network(text)

    def test_non_strings_rejected(self) -> None:
        for value in (None, 8, b"10.0.0.0/8", ("10.0.0.0", 8), ipaddress.ip_network("10.0.0.0/8")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(IPAllowlistError, "must be a string"):
                    parse_network(value)


class TestCidrAllowlist(unittest.TestCase):
    def test_ipv4_boundaries(self) -> None:
        allowlist = CidrAllowlist(["192.168.1.0/24"])
        self.assertTrue(allowlist.allows("192.168.1.0"))
        self.assertTrue(allowlist.allows("192.168.1.255"))
        self.assertFalse(allowlist.allows("192.168.0.255"))
        self.assertFalse(allowlist.allows("192.168.2.0"))

    def test_ipv6_boundaries(self) -> None:
        allowlist = CidrAllowlist(["2001:db8::/32"])
        self.assertTrue(allowlist.allows("2001:db8::"))
        self.assertTrue(allowlist.allows("2001:db8:ffff:ffff:ffff:ffff:ffff:ffff"))
        self.assertFalse(allowlist.allows("2001:db7:ffff:ffff:ffff:ffff:ffff:ffff"))
        self.assertFalse(allowlist.allows("2001:db9::"))

    def test_families_never_cross_match(self) -> None:
        self.assertFalse(CidrAllowlist(["0.0.0.0/0"]).allows("::1"))
        self.assertFalse(CidrAllowlist(["0.0.0.0/0"]).allows("::ffff:10.0.0.1"))
        self.assertFalse(CidrAllowlist(["::/0"]).allows("10.0.0.1"))

    def test_match_returns_most_specific_network(self) -> None:
        allowlist = CidrAllowlist(["10.0.0.0/8", "10.1.0.0/16", "::/0"])
        self.assertEqual(allowlist.match("10.1.2.3"), ipaddress.ip_network("10.1.0.0/16"))
        self.assertEqual(allowlist.match("10.2.0.1"), ipaddress.ip_network("10.0.0.0/8"))
        self.assertIsNone(allowlist.match("11.0.0.1"))

    def test_entries_are_deduplicated_and_sorted(self) -> None:
        allowlist = CidrAllowlist(
            ["2001:DB8::/32", "10.0.0.0/16", "10.0.0.0/8", "2001:db8:0::/32"]
        )
        self.assertEqual(
            [str(net) for net in allowlist.networks],
            ["10.0.0.0/8", "10.0.0.0/16", "2001:db8::/32"],
        )

    def test_accepts_one_shot_iterable(self) -> None:
        allowlist = CidrAllowlist(entry for entry in ["10.0.0.0/8"])
        self.assertTrue(allowlist.allows("10.0.0.1"))
        self.assertTrue(allowlist.allows("10.0.0.2"))

    def test_empty_allowlist_denies(self) -> None:
        self.assertFalse(CidrAllowlist().allows("127.0.0.1"))
        self.assertFalse(is_allowed("::1", []))

    def test_empty_allowlist_still_validates_address(self) -> None:
        with self.assertRaises(IPAllowlistError):
            CidrAllowlist().allows("nope")

    def test_one_invalid_entry_rejects_allowlist(self) -> None:
        with self.assertRaises(IPAllowlistError):
            is_allowed("10.0.0.1", ["10.0.0.0/8", "bad"])

    def test_invalid_containers_rejected(self) -> None:
        for value in ("10.0.0.0/8", b"10.0.0.0/8", None, 1):
            with self.subTest(value=value):
                with self.assertRaisesRegex(IPAllowlistError, "iterable"):
                    CidrAllowlist(value)

    def test_is_immutable(self) -> None:
        allowlist = CidrAllowlist(["10.0.0.0/8"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            allowlist.networks = ()

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(IPAllowlistError, ValueError))


if __name__ == "__main__":
    unittest.main()
