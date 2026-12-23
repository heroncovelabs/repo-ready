from __future__ import annotations

from pathlib import Path

import pytest

from repo_ready.hosts_file_entry_parser_a23p2_d23m2_113 import (
    HostsEntry,
    HostsParseResult,
    InvalidHostsLine,
    parse_hosts_file,
    parse_hosts_text,
)

SAMPLE = """\
# loopback and friends
127.0.0.1 localhost  # loopback
::1 localhost ip6-localhost
10.0.0.5 db.internal db
999.1.1.1 bad
192.168.1.1
"""


def test_parses_ipv4_and_ipv6_entries_with_line_numbers() -> None:
    result = parse_hosts_text(SAMPLE)
    assert result.entries == (
        HostsEntry(line_number=2, ip="127.0.0.1", ip_version=4, hostnames=("localhost",)),
        HostsEntry(
            line_number=3,
            ip="::1",
            ip_version=6,
            hostnames=("localhost", "ip6-localhost"),
        ),
        HostsEntry(
            line_number=4,
            ip="10.0.0.5",
            ip_version=4,
            hostnames=("db.internal", "db"),
        ),
    )


def test_invalid_lines_are_flagged_not_raised() -> None:
    result = parse_hosts_text(SAMPLE)
    assert result.invalid == (
        InvalidHostsLine(
            line_number=5,
            raw="999.1.1.1 bad",
            reason="invalid IP address: '999.1.1.1'",
        ),
        InvalidHostsLine(
            line_number=6,
            raw="192.168.1.1",
            reason="no hostnames listed for address",
        ),
    )
    assert result.is_valid is False


def test_comments_and_blank_lines_are_ignored() -> None:
    result = parse_hosts_text("# only a comment\n\n   \n\t# indented\n")
    assert result == HostsParseResult(entries=(), invalid=())
    assert result.is_valid is True


def test_empty_text_gives_empty_result() -> None:
    result = parse_hosts_text("")
    assert result.entries == ()
    assert result.invalid == ()
    assert result.ip_to_hostnames() == {}


def test_inline_comment_after_hostnames_is_dropped() -> None:
    result = parse_hosts_text("10.1.2.3 host1 host2 # trailing words here")
    assert result.entries[0].hostnames == ("host1", "host2")


def test_hash_only_line_is_ignored_and_not_invalid() -> None:
    result = parse_hosts_text("#\n")
    assert result.entries == ()
    assert result.invalid == ()


def test_ipv6_is_normalised_to_compressed_lowercase() -> None:
    result = parse_hosts_text("2001:DB8:0:0:0:0:0:1 example")
    assert result.entries[0].ip == "2001:db8::1"
    assert result.entries[0].ip_version == 6


def test_ipv4_is_kept_as_written_when_canonical() -> None:
    result = parse_hosts_text("192.0.2.10 example.test")
    assert result.entries[0].ip == "192.0.2.10"
    assert result.entries[0].ip_version == 4


def test_leading_zero_ipv4_is_flagged_invalid() -> None:
    result = parse_hosts_text("010.0.0.1 host")
    assert result.entries == ()
    assert len(result.invalid) == 1
    assert result.invalid[0].reason == "invalid IP address: '010.0.0.1'"


def test_hostname_only_token_is_flagged_as_invalid_ip() -> None:
    result = parse_hosts_text("localhost 127.0.0.1")
    assert result.entries == ()
    assert result.invalid[0].reason == "invalid IP address: 'localhost'"


def test_tabs_and_repeated_spaces_separate_tokens() -> None:
    result = parse_hosts_text("127.0.0.1\t\tlocalhost     loopback")
    assert result.entries[0].hostnames == ("localhost", "loopback")


def test_crlf_line_endings_are_handled() -> None:
    result = parse_hosts_text("127.0.0.1 a\r\n::1 b\r\n")
    assert [e.ip for e in result.entries] == ["127.0.0.1", "::1"]
    assert [e.line_number for e in result.entries] == [1, 2]


def test_ip_to_hostnames_merges_and_dedupes_in_first_seen_order() -> None:
    text = "127.0.0.1 localhost\n10.0.0.1 api\n127.0.0.1 loopback localhost\n"
    mapping = parse_hosts_text(text).ip_to_hostnames()
    assert mapping == {
        "127.0.0.1": ("localhost", "loopback"),
        "10.0.0.1": ("api",),
    }
    assert list(mapping) == ["127.0.0.1", "10.0.0.1"]


def test_non_string_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        parse_hosts_text(b"127.0.0.1 localhost")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_hosts_text(None)  # type: ignore[arg-type]


def test_parse_hosts_file_reads_utf8_file(tmp_path: Path) -> None:
    hosts = tmp_path / "hosts"
    hosts.write_text(SAMPLE, encoding="utf-8")
    from_file = parse_hosts_file(hosts)
    assert from_file == parse_hosts_text(SAMPLE)
    assert len(from_file.entries) == 3
    assert len(from_file.invalid) == 2


def test_parse_hosts_file_accepts_string_path(tmp_path: Path) -> None:
    hosts = tmp_path / "hosts"
    hosts.write_text("10.0.0.2 svc\n", encoding="utf-8")
    result = parse_hosts_file(str(hosts))
    assert result.entries[0].hostnames == ("svc",)


def test_parse_hosts_file_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_hosts_file(tmp_path / "does-not-exist")
