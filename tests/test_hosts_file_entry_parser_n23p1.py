import dataclasses
import pathlib
import tempfile
import unittest

from repo_ready.hosts_file_entry_parser_n23p1 import (
    REASON_INVALID_ADDRESS,
    REASON_INVALID_HOSTNAME,
    REASON_MISSING_HOSTNAME,
    HostsEntry,
    HostsFileError,
    HostsFileResult,
    InvalidHostsEntry,
    addresses_for_hostname,
    is_valid_hostname,
    parse_hosts_file,
    parse_hosts_text,
)

HOSTS_SAMPLE = """\
# Standard host addresses
127.0.0.1\tlocalhost
::1         localhost ip6-localhost ip6-loopback

# Others
192.168.1.10   app.internal  # trailing comment
"""


class TestParseHostsTextValid(unittest.TestCase):
    def test_sample_yields_expected_entries(self) -> None:
        result = parse_hosts_text(HOSTS_SAMPLE)
        self.assertTrue(result.valid)
        self.assertEqual(result.invalid, ())
        self.assertEqual(
            result.entries,
            (
                HostsEntry(2, "127.0.0.1", 4, ("localhost",)),
                HostsEntry(3, "::1", 6, ("localhost", "ip6-localhost", "ip6-loopback")),
                HostsEntry(6, "192.168.1.10", 4, ("app.internal",)),
            ),
        )

    def test_line_numbers_count_comments_and_blank_lines(self) -> None:
        result = parse_hosts_text("\n\n# c\n10.0.0.1 a\n")
        self.assertEqual(result.entries[0].line_number, 4)

    def test_empty_input_gives_no_entries_and_no_errors(self) -> None:
        result = parse_hosts_text("")
        self.assertEqual(result, HostsFileResult(entries=(), invalid=()))
        self.assertTrue(result.valid)

    def test_only_comments_and_blank_lines(self) -> None:
        result = parse_hosts_text("# one\n\n   \n\t# two\n")
        self.assertEqual(result.entries, ())
        self.assertEqual(result.invalid, ())

    def test_full_line_and_trailing_comments_are_ignored(self) -> None:
        result = parse_hosts_text("# 10.0.0.9 hidden\n10.0.0.1 a b # not c\n")
        self.assertEqual(result.entries, (HostsEntry(2, "10.0.0.1", 4, ("a", "b")),))

    def test_hash_inside_token_still_starts_comment(self) -> None:
        result = parse_hosts_text("10.0.0.1 host#name\n")
        self.assertEqual(result.entries, (HostsEntry(1, "10.0.0.1", 4, ("host",)),))

    def test_tabs_and_runs_of_spaces_separate_tokens(self) -> None:
        result = parse_hosts_text("10.0.0.1\t\ta\t  b \n")
        self.assertEqual(result.entries[0].hostnames, ("a", "b"))

    def test_crlf_and_bare_cr_line_endings(self) -> None:
        result = parse_hosts_text("10.0.0.1 a\r\n10.0.0.2 b\r10.0.0.3 c\n")
        self.assertEqual(
            [entry.address for entry in result.entries],
            ["10.0.0.1", "10.0.0.2", "10.0.0.3"],
        )

    def test_leading_byte_order_mark_is_ignored(self) -> None:
        result = parse_hosts_text("\N{ZERO WIDTH NO-BREAK SPACE}10.0.0.1 a\n")
        self.assertEqual(result.entries, (HostsEntry(1, "10.0.0.1", 4, ("a",)),))
        self.assertTrue(result.valid)

    def test_duplicate_hostnames_on_one_line_are_collapsed_in_order(self) -> None:
        result = parse_hosts_text("10.0.0.1 b a b c a\n")
        self.assertEqual(result.entries[0].hostnames, ("b", "a", "c"))

    def test_hostnames_keep_their_original_case(self) -> None:
        result = parse_hosts_text("10.0.0.1 MyHost\n")
        self.assertEqual(result.entries[0].hostnames, ("MyHost",))

    def test_ipv4_with_leading_zeros_is_rejected(self) -> None:
        result = parse_hosts_text("010.000.000.001 a\n")
        self.assertEqual(result.entries, ())
        self.assertEqual(
            result.invalid,
            (InvalidHostsEntry(1, "010.000.000.001 a", REASON_INVALID_ADDRESS),),
        )

    def test_ipv6_address_is_compressed_and_lowercased(self) -> None:
        result = parse_hosts_text("FE80:0000:0000:0000:0000:0000:0000:0001 link\n")
        self.assertEqual(result.entries[0].address, "fe80::1")
        self.assertEqual(result.entries[0].version, 6)

    def test_ipv4_mapped_ipv6_address_is_accepted(self) -> None:
        result = parse_hosts_text("::ffff:10.0.0.1 mapped\n")
        self.assertEqual(len(result.entries), 1)
        self.assertEqual(result.entries[0].version, 6)
        self.assertEqual(result.entries[0].hostnames, ("mapped",))

    def test_mixed_families_keep_source_order(self) -> None:
        result = parse_hosts_text("::1 a\n127.0.0.1 b\n")
        self.assertEqual([entry.version for entry in result.entries], [6, 4])

    def test_one_address_may_map_many_lines(self) -> None:
        result = parse_hosts_text("10.0.0.1 a\n10.0.0.1 b\n")
        self.assertEqual(len(result.entries), 2)
        self.assertEqual(addresses_for_hostname(result, "a"), ("10.0.0.1",))

    def test_hostname_with_hyphen_inside_is_valid(self) -> None:
        result = parse_hosts_text("10.0.0.1 xn--bcher-kva.example my-host\n")
        self.assertEqual(
            result.entries[0].hostnames, ("xn--bcher-kva.example", "my-host")
        )

    def test_entry_and_result_are_frozen(self) -> None:
        result = parse_hosts_text("10.0.0.1 a\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.entries[0].address = "10.0.0.2"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.invalid = ()  # type: ignore[misc]


class TestParseHostsTextInvalid(unittest.TestCase):
    def assertSingleInvalid(self, text: str, reason: str, content: str) -> None:
        result = parse_hosts_text(text)
        self.assertEqual(result.entries, ())
        self.assertFalse(result.valid)
        self.assertEqual(
            result.invalid,
            (InvalidHostsEntry(1, content, reason),),
        )

    def test_non_ip_first_token_is_invalid_address(self) -> None:
        self.assertSingleInvalid("localhost 127.0.0.1\n", REASON_INVALID_ADDRESS, "localhost 127.0.0.1")

    def test_out_of_range_ipv4_is_invalid_address(self) -> None:
        self.assertSingleInvalid("256.0.0.1 a\n", REASON_INVALID_ADDRESS, "256.0.0.1 a")

    def test_truncated_ipv4_is_invalid_address(self) -> None:
        self.assertSingleInvalid("127.0.0 a\n", REASON_INVALID_ADDRESS, "127.0.0 a")

    def test_malformed_ipv6_is_invalid_address(self) -> None:
        self.assertSingleInvalid("::1::2 a\n", REASON_INVALID_ADDRESS, "::1::2 a")

    def test_ipv6_with_out_of_range_group_is_invalid_address(self) -> None:
        self.assertSingleInvalid("fe80::12345 a\n", REASON_INVALID_ADDRESS, "fe80::12345 a")

    def test_address_only_line_is_missing_hostname(self) -> None:
        self.assertSingleInvalid("10.0.0.1\n", REASON_MISSING_HOSTNAME, "10.0.0.1")

    def test_address_followed_only_by_comment_is_missing_hostname(self) -> None:
        self.assertSingleInvalid("10.0.0.1   # nothing here\n", REASON_MISSING_HOSTNAME, "10.0.0.1")

    def test_hostname_with_underscore_is_invalid(self) -> None:
        self.assertSingleInvalid("10.0.0.1 bad_name\n", REASON_INVALID_HOSTNAME, "10.0.0.1 bad_name")

    def test_label_starting_with_hyphen_is_invalid(self) -> None:
        self.assertSingleInvalid("10.0.0.1 -bad.example\n", REASON_INVALID_HOSTNAME, "10.0.0.1 -bad.example")

    def test_label_ending_with_hyphen_is_invalid(self) -> None:
        self.assertSingleInvalid("10.0.0.1 bad-.example\n", REASON_INVALID_HOSTNAME, "10.0.0.1 bad-.example")

    def test_empty_label_is_invalid(self) -> None:
        self.assertSingleInvalid("10.0.0.1 a..b\n", REASON_INVALID_HOSTNAME, "10.0.0.1 a..b")

    def test_one_bad_hostname_rejects_the_whole_line(self) -> None:
        result = parse_hosts_text("10.0.0.1 good bad_name\n")
        self.assertEqual(result.entries, ())
        self.assertEqual(
            result.invalid,
            (InvalidHostsEntry(1, "10.0.0.1 good bad_name", REASON_INVALID_HOSTNAME),),
        )

    def test_invalid_lines_are_flagged_and_valid_lines_kept_in_order(self) -> None:
        text = (
            "10.0.0.1 first\n"
            "not-an-ip host\n"
            "# comment\n"
            "10.0.0.2\n"
            "::1 last\n"
        )
        result = parse_hosts_text(text)
        self.assertEqual(
            [entry.address for entry in result.entries],
            ["10.0.0.1", "::1"],
        )
        self.assertEqual(
            result.invalid,
            (
                InvalidHostsEntry(2, "not-an-ip host", REASON_INVALID_ADDRESS),
                InvalidHostsEntry(4, "10.0.0.2", REASON_MISSING_HOSTNAME),
            ),
        )
        self.assertFalse(result.valid)

    def test_invalid_content_has_comment_stripped(self) -> None:
        result = parse_hosts_text("10.0.0.1 bad_name # note\n")
        self.assertEqual(result.invalid[0].content, "10.0.0.1 bad_name")

    def test_parsing_is_deterministic(self) -> None:
        text = "10.0.0.2 b\n bogus\n::1 a\n10.0.0.1\n"
        self.assertEqual(parse_hosts_text(text), parse_hosts_text(text))


class TestParseHostsTextTypes(unittest.TestCase):
    def test_bytes_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_hosts_text(b"10.0.0.1 a\n")  # type: ignore[arg-type]

    def test_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_hosts_text(None)  # type: ignore[arg-type]


class TestIsValidHostname(unittest.TestCase):
    def test_accepts_simple_and_dotted_names(self) -> None:
        for name in ("localhost", "a", "app.internal", "A-1.b2.example", "xn--bcher-kva.example"):
            with self.subTest(name=name):
                self.assertTrue(is_valid_hostname(name))

    def test_accepts_name_of_exactly_253_characters(self) -> None:
        name = ".".join(["a" * 63, "a" * 63, "a" * 63, "a" * 61])
        self.assertEqual(len(name), 253)
        self.assertTrue(is_valid_hostname(name))

    def test_rejects_name_longer_than_253_characters(self) -> None:
        name = ".".join(["a" * 63, "a" * 63, "a" * 63, "a" * 62])
        self.assertEqual(len(name), 254)
        self.assertFalse(is_valid_hostname(name))

    def test_accepts_label_of_exactly_63_characters(self) -> None:
        self.assertTrue(is_valid_hostname("a" * 63))

    def test_rejects_label_longer_than_63_characters(self) -> None:
        self.assertFalse(is_valid_hostname("a" * 64))

    def test_rejects_empty_name(self) -> None:
        self.assertFalse(is_valid_hostname(""))

    def test_rejects_empty_labels_and_trailing_dot(self) -> None:
        for name in (".", "a.", ".a", "a..b"):
            with self.subTest(name=name):
                self.assertFalse(is_valid_hostname(name))

    def test_rejects_illegal_characters(self) -> None:
        for name in ("bad_name", "sp ace", "under_score.example", "star*", "ünicode.example"):
            with self.subTest(name=name):
                self.assertFalse(is_valid_hostname(name))

    def test_rejects_leading_or_trailing_hyphen_in_label(self) -> None:
        for name in ("-a", "a-", "a.-b", "a-.b"):
            with self.subTest(name=name):
                self.assertFalse(is_valid_hostname(name))


class TestAddressesForHostname(unittest.TestCase):
    def setUp(self) -> None:
        self.result = parse_hosts_text(
            "127.0.0.1 localhost\n"
            "::1 localhost ip6-localhost\n"
            "10.0.0.5 LocalHost\n"
            "10.0.0.5 other\n"
            "bogus\n"
        )

    def test_returns_all_addresses_in_source_order(self) -> None:
        self.assertEqual(
            addresses_for_hostname(self.result, "localhost"),
            ("127.0.0.1", "::1", "10.0.0.5"),
        )

    def test_lookup_is_case_insensitive(self) -> None:
        self.assertEqual(addresses_for_hostname(self.result, "LOCALHOST"), addresses_for_hostname(self.result, "localhost"))

    def test_duplicate_addresses_are_reported_once(self) -> None:
        result = parse_hosts_text("10.0.0.1 a\n10.0.0.1 a\n")
        self.assertEqual(addresses_for_hostname(result, "a"), ("10.0.0.1",))

    def test_unknown_hostname_gives_empty_tuple(self) -> None:
        self.assertEqual(addresses_for_hostname(self.result, "missing"), ())

    def test_invalid_lines_do_not_contribute(self) -> None:
        self.assertEqual(addresses_for_hostname(self.result, "bogus"), ())


class TestParseHostsFile(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = pathlib.Path(self._tmp.name)

    def write(self, name: str, data: bytes) -> pathlib.Path:
        path = self.dir / name
        path.write_bytes(data)
        return path

    def test_reads_utf8_file_and_matches_text_parser(self) -> None:
        path = self.write("hosts", HOSTS_SAMPLE.encode("utf-8"))
        self.assertEqual(parse_hosts_file(path), parse_hosts_text(HOSTS_SAMPLE))

    def test_accepts_path_as_string(self) -> None:
        path = self.write("hosts", b"10.0.0.1 a\n")
        result = parse_hosts_file(str(path))
        self.assertEqual(result.entries, (HostsEntry(1, "10.0.0.1", 4, ("a",)),))

    def test_empty_file_gives_empty_result(self) -> None:
        path = self.write("hosts", b"")
        self.assertEqual(parse_hosts_file(path), HostsFileResult(entries=(), invalid=()))

    def test_invalid_utf8_raises_hosts_file_error(self) -> None:
        path = self.write("hosts", b"10.0.0.1 \xff\xfe\n")
        with self.assertRaises(HostsFileError) as ctx:
            parse_hosts_file(path)
        self.assertIn(str(path), str(ctx.exception))

    def test_hosts_file_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(HostsFileError, ValueError))

    def test_missing_file_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            parse_hosts_file(self.dir / "does-not-exist")

    def test_directory_raises_os_error(self) -> None:
        with self.assertRaises(OSError):
            parse_hosts_file(self.dir)

    def test_bom_in_file_is_ignored(self) -> None:
        path = self.write("hosts", "\N{ZERO WIDTH NO-BREAK SPACE}10.0.0.1 a\n".encode("utf-8"))
        result = parse_hosts_file(path)
        self.assertEqual(result.entries, (HostsEntry(1, "10.0.0.1", 4, ("a",)),))


if __name__ == "__main__":
    unittest.main()
