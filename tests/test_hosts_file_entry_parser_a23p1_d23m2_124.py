from __future__ import annotations

from pathlib import Path

import pytest

from repo_ready.hosts_file_entry_parser_a23p1_d23m2_124 import (
    HostsEntry,
    HostsParseResult,
    InvalidHostsLine,
    parse_hosts_file,
    parse_hosts_text,
)


def test_basic_ipv4_entry() -> None:
    result = parse_hosts_text("127.0.0.1 localhost\n")
    assert result.entries == [HostsEntry(1, "127.0.0.1", 4, ("localhost",))]
    assert result.invalid == []
    assert result.is_clean


def test_basic_ipv6_entry() -> None:
    result = parse_hosts_text("::1 localhost ip6-localhost\n")
    assert result.entries == [HostsEntry(1, "::1", 6, ("localhost", "ip6-localhost"))]


def test_multiple_aliases_preserve_order() -> None:
    result = parse_hosts_text("10.0.0.5 db db.internal alias3\n")
    assert result.entries[0].hostnames == ("db", "db.internal", "alias3")


def test_comments_and_blank_lines_are_ignored() -> None:
    text = "# header comment\n\n   \n127.0.0.1 localhost # trailing\n# only comment\n"
    result = parse_hosts_text(text)
    assert len(result.entries) == 1
    assert result.entries[0].line_number == 4
    assert result.invalid == []


def test_inline_comment_removed_from_hostnames() -> None:
    result = parse_hosts_text("10.1.1.1 web#not-a-host\n")
    assert result.entries == [HostsEntry(1, "10.1.1.1", 4, ("web",))]


def test_tabs_and_extra_whitespace_split_fields() -> None:
    result = parse_hosts_text("\t192.168.1.10\t\tserver   srv\t\n")
    assert result.entries[0].ip == "192.168.1.10"
    assert result.entries[0].hostnames == ("server", "srv")


def test_crlf_line_endings_are_handled() -> None:
    result = parse_hosts_text("127.0.0.1 localhost\r\n::1 localhost\r\n")
    assert [e.line_number for e in result.entries] == [1, 2]
    assert result.invalid == []


def test_line_numbers_count_skipped_lines() -> None:
    result = parse_hosts_text("# c\n\n10.0.0.1 a\n")
    assert result.entries[0].line_number == 3


def test_empty_text_gives_empty_result() -> None:
    result = parse_hosts_text("")
    assert result == HostsParseResult()
    assert result.is_clean


def test_only_comments_gives_empty_result() -> None:
    result = parse_hosts_text("# one\n# two\n")
    assert result.entries == []
    assert result.invalid == []


def test_invalid_ipv4_is_flagged_not_raised() -> None:
    result = parse_hosts_text("256.0.0.1 bad\n")
    assert result.entries == []
    assert len(result.invalid) == 1
    bad = result.invalid[0]
    assert isinstance(bad, InvalidHostsLine)
    assert bad.line_number == 1
    assert bad.raw == "256.0.0.1 bad"
    assert "invalid IP address" in bad.reason
    assert not result.is_clean


def test_invalid_ipv6_is_flagged() -> None:
    result = parse_hosts_text("fe80:::1 host\n")
    assert result.entries == []
    assert "invalid IP address" in result.invalid[0].reason


def test_non_ip_first_field_is_flagged() -> None:
    result = parse_hosts_text("localhost 127.0.0.1\n")
    assert result.entries == []
    assert result.invalid[0].line_number == 1


def test_ip_without_hostnames_is_flagged() -> None:
    result = parse_hosts_text("127.0.0.1\n127.0.0.1   # comment only\n")
    assert [i.reason for i in result.invalid] == ["no hostnames given"] * 2
    assert [i.line_number for i in result.invalid] == [1, 2]


def test_malformed_hostname_is_flagged() -> None:
    result = parse_hosts_text("127.0.0.1 good bad..name\n")
    assert result.entries == []
    assert "invalid hostname: 'bad..name'" == result.invalid[0].reason


def test_hostname_with_illegal_character_is_flagged() -> None:
    result = parse_hosts_text("127.0.0.1 exa$mple\n")
    assert result.invalid[0].reason == "invalid hostname: 'exa$mple'"


def test_hostname_leading_hyphen_is_flagged() -> None:
    result = parse_hosts_text("127.0.0.1 -bad\n")
    assert result.invalid[0].reason == "invalid hostname: '-bad'"


def test_hostname_label_too_long_is_flagged() -> None:
    long_label = "a" * 64
    result = parse_hosts_text(f"127.0.0.1 {long_label}\n")
    assert result.entries == []
    assert result.invalid[0].reason.startswith("invalid hostname:")


def test_hostname_label_at_max_length_is_accepted() -> None:
    label = "a" * 63
    result = parse_hosts_text(f"127.0.0.1 {label}\n")
    assert result.entries[0].hostnames == (label,)


def test_hostname_total_length_limit() -> None:
    too_long = ".".join(["a" * 63] * 4)  # 255 characters
    result = parse_hosts_text(f"127.0.0.1 {too_long}\n")
    assert result.entries == []
    ok = ".".join(["a" * 63, "a" * 63, "a" * 63, "a" * 61])  # 253 characters
    result_ok = parse_hosts_text(f"127.0.0.1 {ok}\n")
    assert result_ok.entries[0].hostnames == (ok,)


def test_trailing_dot_hostname_accepted() -> None:
    result = parse_hosts_text("127.0.0.1 example.com.\n")
    assert result.entries[0].hostnames == ("example.com.",)


def test_one_bad_name_invalidates_whole_line() -> None:
    result = parse_hosts_text("10.0.0.1 good bad!\n10.0.0.2 ok\n")
    assert [e.ip for e in result.entries] == ["10.0.0.2"]
    assert result.invalid[0].line_number == 1


def test_mixed_file_keeps_order_and_flags() -> None:
    text = (
        "# hosts\n"
        "127.0.0.1 localhost\n"
        "999.1.1.1 nope\n"
        "::1 localhost ip6-localhost\n"
        "10.0.0.7\n"
        "fe80::1%eth0 linklocal\n"
    )
    result = parse_hosts_text(text)
    assert [(e.line_number, e.ip_version) for e in result.entries] == [
        (2, 4),
        (4, 6),
        (6, 6),
    ]
    assert [i.line_number for i in result.invalid] == [3, 5]


def test_ipv6_zone_identifier_accepted() -> None:
    result = parse_hosts_text("fe80::1%eth0 linklocal\n")
    assert result.entries[0].ip == "fe80::1%eth0"
    assert result.entries[0].ip_version == 6


def test_ipv4_mapped_ipv6_is_version_6() -> None:
    result = parse_hosts_text("::ffff:192.0.2.1 mapped\n")
    assert result.entries[0].ip_version == 6


def test_hostname_map_uses_first_ip_and_lowercase_keys() -> None:
    text = "10.0.0.1 Web\n10.0.0.2 web API\n"
    result = parse_hosts_text(text)
    assert result.hostname_map() == {"web": "10.0.0.1", "api": "10.0.0.2"}


def test_hostname_map_empty_when_no_entries() -> None:
    assert parse_hosts_text("# nothing\n").hostname_map() == {}


def test_non_string_text_raises_type_error() -> None:
    with pytest.raises(TypeError, match="text must be a str"):
        parse_hosts_text(b"127.0.0.1 localhost")  # type: ignore[arg-type]


def test_parse_hosts_file_reads_utf8_file(tmp_path: Path) -> None:
    hosts = tmp_path / "hosts"
    hosts.write_text("127.0.0.1 localhost\n# c\n10.0.0.1 x\n", encoding="utf-8")
    result = parse_hosts_file(str(hosts))
    assert [e.ip for e in result.entries] == ["127.0.0.1", "10.0.0.1"]


def test_parse_hosts_file_accepts_path_object(tmp_path: Path) -> None:
    hosts = tmp_path / "hosts"
    hosts.write_text("::1 localhost\n", encoding="utf-8")
    assert parse_hosts_file(hosts).entries[0].ip == "::1"


def test_parse_hosts_file_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_hosts_file(tmp_path / "missing")


def test_parse_hosts_file_rejects_bad_type() -> None:
    with pytest.raises(TypeError, match="path must be str or Path"):
        parse_hosts_file(123)  # type: ignore[arg-type]
