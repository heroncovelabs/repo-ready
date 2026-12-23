import unittest

from repo_ready.hosts_file_entry_parser_m23p1 import (
    HostsEntry,
    HostsIssue,
    HostsParseError,
    build_host_map,
    is_valid_hostname,
    parse_hosts,
    parse_hosts_line,
    strip_comment,
)


class TestHostsParser(unittest.TestCase):
    def test_basic_ipv4_and_ipv6(self) -> None:
        r = parse_hosts("127.0.0.1 localhost loopback\n::1 ip6-localhost\n")
        self.assertEqual(r.issues, ())
        self.assertEqual(
            r.entries,
            (
                HostsEntry(1, "127.0.0.1", 4, ("localhost", "loopback")),
                HostsEntry(2, "::1", 6, ("ip6-localhost",)),
            ),
        )

    def test_comments_and_blank_lines(self) -> None:
        text = "# header\n\n   \n10.0.0.1\thost # trailing\n  # indented\n"
        r = parse_hosts(text)
        self.assertEqual(len(r.entries), 1)
        self.assertEqual(r.entries[0].line_number, 4)
        self.assertEqual(r.entries[0].hostnames, ("host",))
        self.assertEqual(r.issues, ())

    def test_invalid_ip_flagged(self) -> None:
        r = parse_hosts("999.1.1.1 bad\n1.2.3 short\nok.example 1.1.1.1\n")
        self.assertEqual(r.entries, ())
        self.assertEqual([i.line_number for i in r.issues], [1, 2, 3])
        self.assertIn("invalid IP address: 999.1.1.1", r.issues[0].reason)

    def test_missing_hostnames(self) -> None:
        r = parse_hosts("127.0.0.1  # only comment\n")
        self.assertEqual(r.issues[0].reason, "no hostnames for address")

    def test_invalid_hostname(self) -> None:
        for name in ("-bad", "a..b", "bad!", "a" * 64):
            r = parse_hosts(f"1.1.1.1 good {name}\n")
            self.assertEqual(len(r.issues), 1, name)
            self.assertEqual(r.entries, ())

    def test_ipv6_normalised(self) -> None:
        r = parse_hosts("2001:0db8:0000::0001 h\n")
        self.assertEqual(r.entries[0].address, "2001:db8::1")

    def test_crlf_and_bom(self) -> None:
        r = parse_hosts("\ufeff1.1.1.1 a\r\n2.2.2.2 b\r\n")
        self.assertEqual([e.address for e in r.entries], ["1.1.1.1", "2.2.2.2"])

    def test_empty_text(self) -> None:
        r = parse_hosts("")
        self.assertEqual((r.entries, r.issues), ((), ()))

    def test_strict_raises(self) -> None:
        with self.assertRaises(HostsParseError) as cm:
            parse_hosts("1.1.1.1 a\nnope b\n", strict=True)
        self.assertIn("line 2", str(cm.exception))

    def test_strict_ok(self) -> None:
        self.assertEqual(len(parse_hosts("1.1.1.1 a\n", strict=True).entries), 1)

    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            parse_hosts(b"1.1.1.1 a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_hosts_line(None)  # type: ignore[arg-type]

    def test_parse_line(self) -> None:
        self.assertIsNone(parse_hosts_line("# x"))
        self.assertIsInstance(parse_hosts_line("bad host"), HostsIssue)
        e = parse_hosts_line("1.1.1.1 a", 7)
        assert isinstance(e, HostsEntry)
        self.assertEqual(e.line_number, 7)

    def test_helpers(self) -> None:
        self.assertEqual(strip_comment(" a b # c "), "a b")
        self.assertTrue(is_valid_hostname("example.com."))
        self.assertTrue(is_valid_hostname("a_b.example"))
        self.assertFalse(is_valid_hostname(""))
        self.assertFalse(is_valid_hostname("."))
        self.assertFalse(is_valid_hostname("a-.com"))

    def test_host_map_deterministic(self) -> None:
        r = parse_hosts("2.2.2.2 B a\n1.1.1.1 b\n2.2.2.2 b\n")
        self.assertEqual(
            build_host_map(r),
            {"a": ("2.2.2.2",), "b": ("2.2.2.2", "1.1.1.1")},
        )
        self.assertEqual(list(build_host_map(r)), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
