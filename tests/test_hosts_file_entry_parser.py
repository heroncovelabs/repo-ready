from __future__ import annotations

import pytest

from repo_ready.hosts_file_entry_parser import (
    HostsEntry,
    HostsParseError,
    HostsParseResult,
    InvalidHostsLine,
    format_entry,
    iter_entries,
    parse_hosts_file,
    parse_hosts_line,
    parse_hosts_text,
)

SAMPLE = """\
# Static table lookup for all names.
127.0.0.1\tlocalhost localhost.localdomain
::1             localhost ip6-localhost ip6-loopback
fe80::1%lo0     localhost
10.0.0.5        db.internal db   # trailing comment
"""


def test_parse_sample_entries_in_file_order() -> None:
    result = parse_hosts_text(SAMPLE)
    assert result.ok is True
    assert result.invalid == ()
    assert result.ignored == 1
    assert result.entries == (
        HostsEntry("127.0.0.1", ("localhost", "localhost.localdomain"), 2),
        HostsEntry("::1", ("localhost", "ip6-localhost", "ip6-loopback"), 3),
        HostsEntry("fe80::1%lo0", ("localhost",), 4),
        HostsEntry("10.0.0.5", ("db.internal", "db"), 5),
    )


def test_entry_version_flags() -> None:
    result = parse_hosts_text(SAMPLE)
    v4, v6, scoped, _ = result.entries
    assert (v4.version, v4.is_ipv4, v4.is_ipv6) == (4, True, False)
    assert (v6.version, v6.is_ipv4, v6.is_ipv6) == (6, False, True)
    assert scoped.is_ipv6 is True


def test_comments_and_blank_lines_are_ignored() -> None:
    text = "\n# only a comment\n   \n\t# indented comment\n127.0.0.1 a\n"
    result = parse_hosts_text(text)
    assert result.ignored == 4
    assert result.entries == (HostsEntry("127.0.0.1", ("a",), 5),)
    assert result.invalid == ()


def test_inline_comment_after_hostnames() -> None:
    result = parse_hosts_text("192.168.1.1 router router.lan # gateway\n")
    assert result.entries == (
        HostsEntry("192.168.1.1", ("router", "router.lan"), 1),
    )


def test_invalid_ip_is_flagged_not_raised() -> None:
    text = "127.0.0.1 good\n999.1.1.1 bad\nnot-an-ip host\n"
    result = parse_hosts_text(text)
    assert result.ok is False
    assert result.entries == (HostsEntry("127.0.0.1", ("good",), 1),)
    assert result.invalid == (
        InvalidHostsLine(2, "999.1.1.1 bad", "invalid IP address: '999.1.1.1'"),
        InvalidHostsLine(3, "not-an-ip host", "invalid IP address: 'not-an-ip'"),
    )


def test_missing_hostname_is_flagged() -> None:
    result = parse_hosts_text("10.0.0.1\n")
    assert result.entries == ()
    assert result.invalid == (
        InvalidHostsLine(1, "10.0.0.1", "missing hostname"),
    )


def test_address_is_canonicalized() -> None:
    result = parse_hosts_text("::0:1 loop\n0:0:0:0:0:0:0:1 loop6\n")
    assert [entry.address for entry in result.entries] == ["::1", "::1"]


def test_empty_and_whitespace_only_text() -> None:
    for text, ignored in (("", 0), ("\n", 1), ("   \n\t\n", 2)):
        result = parse_hosts_text(text)
        assert result == HostsParseResult(ignored=ignored)
        assert result.ok is True
        assert result.entries == ()
        assert result.invalid == ()


def test_crlf_line_endings() -> None:
    result = parse_hosts_text("127.0.0.1 a\r\n::1 b\r\n")
    assert result.entries == (
        HostsEntry("127.0.0.1", ("a",), 1),
        HostsEntry("::1", ("b",), 2),
    )


def test_start_line_offsets_numbering() -> None:
    result = parse_hosts_text("bad ip\n127.0.0.1 a\n", start_line=10)
    assert result.invalid[0].line_number == 10
    assert result.entries[0].line_number == 11


def test_start_line_must_be_positive() -> None:
    with pytest.raises(HostsParseError):
        parse_hosts_text("127.0.0.1 a\n", start_line=0)


def test_non_string_text_raises() -> None:
    with pytest.raises(HostsParseError):
        parse_hosts_text(b"127.0.0.1 a\n")  # type: ignore[arg-type]


def test_parse_hosts_line_variants() -> None:
    assert parse_hosts_line("127.0.0.1 a b", 7) == HostsEntry(
        "127.0.0.1", ("a", "b"), 7
    )
    assert parse_hosts_line("# comment", 1) is None
    assert parse_hosts_line("   ", 1) is None
    flagged = parse_hosts_line("1.2.3.4.5 host", 3)
    assert isinstance(flagged, InvalidHostsLine)
    assert flagged.line_number == 3


def test_parse_hosts_line_rejects_non_string() -> None:
    with pytest.raises(HostsParseError):
        parse_hosts_line(None)  # type: ignore[arg-type]


def test_lookup_and_mapping_are_deterministic() -> None:
    result = parse_hosts_text(SAMPLE)
    assert result.lookup("localhost") == ("127.0.0.1", "::1", "fe80::1%lo0")
    assert result.lookup("missing") == ()
    mapping = result.to_mapping()
    assert list(mapping) == sorted(mapping)
    assert mapping["db"] == ("10.0.0.5",)
    assert result.hostnames[:2] == ("localhost", "localhost.localdomain")


def test_format_entry_round_trip() -> None:
    entry = HostsEntry("10.0.0.5", ("db.internal", "db"), 1)
    assert format_entry(entry) == "10.0.0.5 db.internal db"
    assert parse_hosts_text(format_entry(entry)).entries == (
        HostsEntry("10.0.0.5", ("db.internal", "db"), 1),
    )
    with pytest.raises(HostsParseError):
        format_entry("10.0.0.5 db")  # type: ignore[arg-type]


def test_iter_entries() -> None:
    result = parse_hosts_text(SAMPLE)
    assert list(iter_entries(result)) == list(result.entries)
    with pytest.raises(HostsParseError):
        list(iter_entries("nope"))  # type: ignore[arg-type]


def test_parse_hosts_file(tmp_path) -> None:
    path = tmp_path / "hosts"
    path.write_text(SAMPLE, encoding="utf-8")
    assert parse_hosts_file(str(path)) == parse_hosts_text(SAMPLE)


def test_parse_hosts_file_missing(tmp_path) -> None:
    with pytest.raises(HostsParseError):
        parse_hosts_file(str(tmp_path / "absent"))


def test_parse_hosts_file_bad_encoding(tmp_path) -> None:
    path = tmp_path / "hosts"
    path.write_bytes(b"127.0.0.1 \xff\xfe\n")
    with pytest.raises(HostsParseError):
        parse_hosts_file(str(path))


def test_parse_hosts_file_rejects_empty_path() -> None:
    with pytest.raises(HostsParseError):
        parse_hosts_file("")


def test_duplicate_hostnames_are_preserved() -> None:
    result = parse_hosts_text("127.0.0.1 dup dup\n")
    assert result.entries[0].hostnames == ("dup", "dup")
    assert result.to_mapping() == {"dup": ("127.0.0.1", "127.0.0.1")}
