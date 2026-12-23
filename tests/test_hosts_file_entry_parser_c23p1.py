import tempfile
import unittest
from pathlib import Path

from repo_ready.hosts_file_entry_parser_c23p1 import (
    REASON_INVALID_HOSTNAME,
    REASON_INVALID_IP,
    REASON_MISSING_HOSTNAME,
    HostsEntry,
    HostsFileReport,
    InvalidHostsEntry,
    parse_hosts_file,
    parse_hosts_text,
)


class TestHappyPath(unittest.TestCase):
    def test_parses_ipv4_and_ipv6_entries_in_order(self) -> None:
        report = parse_hosts_text(
            "127.0.0.1 localhost\n"
            "::1 localhost ip6-localhost ip6-loopback\n"
        )
        self.assertEqual(
            report.entries,
            (
                HostsEntry(1, "127.0.0.1", 4, ("localhost",)),
                HostsEntry(2, "::1", 6, ("localhost", "ip6-localhost", "ip6-loopback")),
            ),
        )
        self.assertEqual(report.invalid, ())
        self.assertTrue(report.ok)

    def test_multiple_hostnames_keep_input_order(self) -> None:
        report = parse_hosts_text("10.0.0.5 zeta alpha mid\n")
        self.assertEqual(report.entries[0].hostnames, ("zeta", "alpha", "mid"))

    def test_tabs_and_repeated_whitespace_separate_fields(self) -> None:
        report = parse_hosts_text("192.168.1.10\t\tweb.local \t  api.local\n")
        self.assertEqual(
            report.entries,
            (HostsEntry(1, "192.168.1.10", 4, ("web.local", "api.local")),),
        )

    def test_trailing_comment_is_removed(self) -> None:
        report = parse_hosts_text("10.1.1.1 host1 host2 # the build box\n")
        self.assertEqual(report.entries[0].hostnames, ("host1", "host2"))

    def test_crlf_line_endings_are_accepted(self) -> None:
        report = parse_hosts_text("10.1.1.1 host1\r\n10.1.1.2 host2\r\n")
        self.assertEqual([e.address for e in report.entries], ["10.1.1.1", "10.1.1.2"])
        self.assertEqual(report.invalid, ())

    def test_empty_input_yields_empty_report(self) -> None:
        report = parse_hosts_text("")
        self.assertEqual(report, HostsFileReport((), ()))
        self.assertTrue(report.ok)

    def test_duplicate_addresses_are_both_reported(self) -> None:
        report = parse_hosts_text("10.0.0.1 a\n10.0.0.1 b\n")
        self.assertEqual(len(report.entries), 2)
        self.assertEqual(report.hostnames_for("10.0.0.1"), ("a", "b"))


class TestIgnoredLines(unittest.TestCase):
    def test_comment_only_and_blank_lines_are_skipped(self) -> None:
        report = parse_hosts_text(
            "# header comment\n\n   \n\t\n10.0.0.1 host # trailing\n# footer\n"
        )
        self.assertEqual(report.entries, (HostsEntry(5, "10.0.0.1", 4, ("host",)),))
        self.assertEqual(report.invalid, ())

    def test_leading_whitespace_before_comment_is_ignored(self) -> None:
        report = parse_hosts_text("   # indented comment\n")
        self.assertEqual(report, HostsFileReport((), ()))

    def test_line_numbers_count_skipped_lines(self) -> None:
        report = parse_hosts_text("\n\n# c\n10.0.0.9 nine\n")
        self.assertEqual(report.entries[0].line, 4)


class TestNormalisation(unittest.TestCase):
    def test_ipv6_is_reported_in_canonical_form(self) -> None:
        report = parse_hosts_text("0:0:0:0:0:0:0:1 localhost\n")
        self.assertEqual(report.entries[0].address, "::1")

    def test_ipv6_uppercase_is_lowercased(self) -> None:
        report = parse_hosts_text("FE80::ABCD host\n")
        self.assertEqual(report.entries[0].address, "fe80::abcd")

    def test_ipv4_leading_zeros_are_rejected(self) -> None:
        report = parse_hosts_text("010.0.0.1 host\n")
        self.assertEqual(report.entries, ())
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_IP)

    def test_ipv4_mapped_ipv6_is_version_6(self) -> None:
        report = parse_hosts_text("::ffff:10.0.0.1 mapped\n")
        self.assertEqual(report.entries[0].version, 6)
        self.assertEqual(report.entries[0].address, "::ffff:10.0.0.1")


class TestHostnamesFor(unittest.TestCase):
    def setUp(self) -> None:
        self.report = parse_hosts_text(
            "::1 localhost\n127.0.0.1 localhost loopback\n0:0::1 ip6-loopback\n"
        )

    def test_finds_all_names_for_address(self) -> None:
        self.assertEqual(self.report.hostnames_for("127.0.0.1"), ("localhost", "loopback"))

    def test_lookup_uses_canonical_ipv6_form(self) -> None:
        self.assertEqual(
            self.report.hostnames_for("0000:0000:0000:0000:0000:0000:0000:0001"),
            ("localhost", "ip6-loopback"),
        )

    def test_unknown_address_returns_empty_tuple(self) -> None:
        self.assertEqual(self.report.hostnames_for("10.9.9.9"), ())

    def test_unparseable_address_returns_empty_tuple(self) -> None:
        self.assertEqual(self.report.hostnames_for("not-an-ip"), ())


class TestInvalidIp(unittest.TestCase):
    def test_non_ip_first_field_is_flagged(self) -> None:
        report = parse_hosts_text("example.com host\n")
        self.assertEqual(
            report.invalid,
            (InvalidHostsEntry(1, "example.com host", REASON_INVALID_IP),),
        )
        self.assertFalse(report.ok)

    def test_out_of_range_octet_is_flagged(self) -> None:
        report = parse_hosts_text("256.1.1.1 host\n")
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_IP)

    def test_too_few_octets_is_flagged(self) -> None:
        report = parse_hosts_text("10.0.1 host\n")
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_IP)

    def test_scoped_ipv6_is_rejected(self) -> None:
        report = parse_hosts_text("fe80::1%eth0 host\n")
        self.assertEqual(report.entries, ())
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_IP)

    def test_malformed_ipv6_is_flagged(self) -> None:
        report = parse_hosts_text("::1::2 host\n")
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_IP)

    def test_bare_integer_is_not_an_ip(self) -> None:
        report = parse_hosts_text("2130706433 host\n")
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_IP)


class TestMissingHostname(unittest.TestCase):
    def test_address_without_names_is_flagged(self) -> None:
        report = parse_hosts_text("10.0.0.1\n")
        self.assertEqual(
            report.invalid,
            (InvalidHostsEntry(1, "10.0.0.1", REASON_MISSING_HOSTNAME),),
        )

    def test_address_followed_only_by_comment_is_flagged(self) -> None:
        report = parse_hosts_text("10.0.0.1 # no name yet\n")
        self.assertEqual(report.invalid[0].reason, REASON_MISSING_HOSTNAME)
        self.assertEqual(report.invalid[0].text, "10.0.0.1")


class TestInvalidHostname(unittest.TestCase):
    def test_hostname_with_underscore_is_flagged(self) -> None:
        report = parse_hosts_text("10.0.0.1 bad_name\n")
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_HOSTNAME)

    def test_label_starting_with_hyphen_is_flagged(self) -> None:
        report = parse_hosts_text("10.0.0.1 -bad.example\n")
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_HOSTNAME)

    def test_empty_label_is_flagged(self) -> None:
        report = parse_hosts_text("10.0.0.1 a..b\n")
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_HOSTNAME)

    def test_label_longer_than_63_characters_is_flagged(self) -> None:
        report = parse_hosts_text(f"10.0.0.1 {'a' * 64}.example\n")
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_HOSTNAME)

    def test_label_of_63_characters_is_accepted(self) -> None:
        name = "a" * 63
        report = parse_hosts_text(f"10.0.0.1 {name}\n")
        self.assertEqual(report.entries[0].hostnames, (name,))

    def test_name_longer_than_253_characters_is_flagged(self) -> None:
        label = "a" * 63
        name = ".".join([label, label, label, label])  # 255 characters
        report = parse_hosts_text(f"10.0.0.1 {name}\n")
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_HOSTNAME)

    def test_one_bad_name_invalidates_whole_line(self) -> None:
        report = parse_hosts_text("10.0.0.1 good.example bad_name\n")
        self.assertEqual(report.entries, ())
        self.assertEqual(report.invalid[0].reason, REASON_INVALID_HOSTNAME)
        self.assertEqual(report.invalid[0].text, "10.0.0.1 good.example bad_name")

    def test_hyphen_and_digits_inside_label_are_accepted(self) -> None:
        report = parse_hosts_text("10.0.0.1 web-01.ex4mple.internal\n")
        self.assertEqual(report.entries[0].hostnames, ("web-01.ex4mple.internal",))


class TestMixedFile(unittest.TestCase):
    def test_valid_and_invalid_lines_are_partitioned_in_order(self) -> None:
        content = (
            "# system hosts\n"
            "127.0.0.1 localhost\n"
            "999.0.0.1 broken\n"
            "::1 localhost ip6-localhost\n"
            "10.0.0.2\n"
            "10.0.0.3 bad_name\n"
        )
        report = parse_hosts_text(content)
        self.assertEqual([e.line for e in report.entries], [2, 4])
        self.assertEqual(
            [(i.line, i.reason) for i in report.invalid],
            [
                (3, REASON_INVALID_IP),
                (5, REASON_MISSING_HOSTNAME),
                (6, REASON_INVALID_HOSTNAME),
            ],
        )
        self.assertFalse(report.ok)

    def test_invalid_text_is_stripped_of_comment(self) -> None:
        report = parse_hosts_text("   bogus   # explanation\n")
        self.assertEqual(report.invalid[0].text, "bogus")

    def test_output_is_deterministic(self) -> None:
        content = "10.0.0.1 a\n::1 b\nnope c\n"
        self.assertEqual(parse_hosts_text(content), parse_hosts_text(content))


class TestTypeErrors(unittest.TestCase):
    def test_bytes_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_hosts_text(b"127.0.0.1 localhost\n")  # type: ignore[arg-type]

    def test_none_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_hosts_text(None)  # type: ignore[arg-type]


class TestParseHostsFile(unittest.TestCase):
    def test_reads_utf8_file_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hosts"
            path.write_text("127.0.0.1 localhost\n# note\n", encoding="utf-8")
            report = parse_hosts_file(path)
        self.assertEqual(report.entries, (HostsEntry(1, "127.0.0.1", 4, ("localhost",)),))

    def test_accepts_string_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hosts"
            path.write_text("::1 localhost\n", encoding="utf-8")
            report = parse_hosts_file(str(path))
        self.assertEqual(report.entries[0].address, "::1")

    def test_non_utf8_file_raises_decode_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hosts"
            path.write_bytes(b"127.0.0.1 \xff\xfe\n")
            with self.assertRaises(UnicodeDecodeError):
                parse_hosts_file(path)

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_hosts_file(Path(tmp) / "absent")


if __name__ == "__main__":
    unittest.main()
