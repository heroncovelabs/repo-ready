import pytest

from repo_ready.hosts_file_entry_parser_a23p1 import (
    INVALID_ADDRESS,
    INVALID_HOSTNAME,
    MISSING_HOSTNAME,
    HostsEntry,
    HostsIssue,
    HostsParseResult,
    hostname_map,
    is_valid_hostname,
    parse_hosts,
    parse_hosts_line,
)

SAMPLE = """\
# /etc/hosts
127.0.0.1   localhost loopback
::1         localhost ip6-localhost   # IPv6 loopback

192.168.1.10\tnas.lan nas
999.1.1.1   broken.lan
10.0.0.5
"""


def test_parse_hosts_sample_entries_and_issues() -> None:
    result = parse_hosts(SAMPLE)

    assert result == HostsParseResult(
        entries=(
            HostsEntry(2, "127.0.0.1", 4, ("localhost", "loopback")),
            HostsEntry(3, "::1", 6, ("localhost", "ip6-localhost")),
            HostsEntry(5, "192.168.1.10", 4, ("nas.lan", "nas")),
        ),
        issues=(
            HostsIssue(6, INVALID_ADDRESS, "999.1.1.1"),
            HostsIssue(7, MISSING_HOSTNAME, "10.0.0.5"),
        ),
    )


def test_parse_hosts_is_deterministic() -> None:
    assert parse_hosts(SAMPLE) == parse_hosts(SAMPLE)


def test_empty_and_comment_only_text() -> None:
    assert parse_hosts("") == HostsParseResult((), ())
    assert parse_hosts("# only\n   \n\t# indented\n") == HostsParseResult((), ())


def test_ipv6_is_normalized_to_canonical_form() -> None:
    entry = parse_hosts_line("2001:0DB8:0000:0000:0000:0000:0000:0001 db", 1)
    assert entry == HostsEntry(1, "2001:db8::1", 6, ("db",))


def test_ipv6_with_scope_id() -> None:
    entry = parse_hosts_line("fe80::1%eth0 router", 4)
    assert entry == HostsEntry(4, "fe80::1%eth0", 6, ("router",))


def test_hostnames_lowercased_and_deduplicated_in_order() -> None:
    entry = parse_hosts_line("10.0.0.1 Web.Example.COM web www WEB", 1)
    assert isinstance(entry, HostsEntry)
    assert entry.hostnames == ("web.example.com", "web", "www")


def test_comment_without_space_and_crlf_line_endings() -> None:
    result = parse_hosts("10.0.0.1 a#comment b\r\n10.0.0.2 c\r\n")
    assert result.entries == (
        HostsEntry(1, "10.0.0.1", 4, ("a",)),
        HostsEntry(2, "10.0.0.2", 4, ("c",)),
    )
    assert result.issues == ()


def test_commented_out_entry_is_ignored() -> None:
    assert parse_hosts_line("# 10.0.0.1 hidden", 1) is None
    assert parse_hosts_line("   ", 1) is None


@pytest.mark.parametrize(
    "address",
    [
        "256.0.0.1",
        "1.2.3",
        "01.2.3.4",
        "10.0.0.1/24",
        "2001:db8:::1",
        "gggg::1",
        "localhost",
    ],
)
def test_invalid_addresses_are_flagged(address: str) -> None:
    assert parse_hosts_line(f"{address} host", 3) == HostsIssue(
        3, INVALID_ADDRESS, address
    )


def test_comment_directly_after_address_means_missing_hostname() -> None:
    assert parse_hosts_line("10.0.0.1#host", 2) == HostsIssue(
        2, MISSING_HOSTNAME, "10.0.0.1"
    )


def test_invalid_hostname_rejects_whole_line() -> None:
    assert parse_hosts_line("10.0.0.1 good bad_name other", 9) == HostsIssue(
        9, INVALID_HOSTNAME, "bad_name"
    )


@pytest.mark.parametrize(
    "name",
    ["localhost", "a", "my-host.example.org", "x1.Y2.z3", "a" * 63, "1.2.3"],
)
def test_is_valid_hostname_accepts(name: str) -> None:
    assert is_valid_hostname(name)


@pytest.mark.parametrize(
    "name",
    [
        "",
        "-start",
        "end-",
        "under_score",
        "double..dot",
        "trailing.",
        ".leading",
        "a" * 64,
        ".".join(["a" * 63] * 4),
        "ünicode",
    ],
)
def test_is_valid_hostname_rejects(name: str) -> None:
    assert not is_valid_hostname(name)


def test_hostname_map_groups_addresses_sorted_by_name() -> None:
    result = parse_hosts(
        "127.0.0.1 localhost\n"
        "::1 localhost\n"
        "10.0.0.1 web\n"
        "10.0.0.1 web\n"
        "10.0.0.2 api\n"
    )
    mapping = hostname_map(result)
    assert mapping == {
        "api": ("10.0.0.2",),
        "localhost": ("127.0.0.1", "::1"),
        "web": ("10.0.0.1",),
    }
    assert list(mapping) == ["api", "localhost", "web"]


def test_hostname_map_ignores_issues() -> None:
    assert hostname_map(parse_hosts("300.0.0.1 bad\n")) == {}


@pytest.mark.parametrize("value", [None, b"127.0.0.1 localhost", 42])
def test_parse_hosts_rejects_non_string(value: object) -> None:
    with pytest.raises(TypeError):
        parse_hosts(value)  # type: ignore[arg-type]


def test_parse_hosts_line_rejects_non_string_line() -> None:
    with pytest.raises(TypeError):
        parse_hosts_line(b"127.0.0.1 x", 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("line_number", [True, 1.0, "1"])
def test_parse_hosts_line_rejects_non_int_line_number(line_number: object) -> None:
    with pytest.raises(TypeError):
        parse_hosts_line("127.0.0.1 x", line_number)  # type: ignore[arg-type]


@pytest.mark.parametrize("line_number", [0, -1])
def test_parse_hosts_line_rejects_non_positive_line_number(line_number: int) -> None:
    with pytest.raises(ValueError):
        parse_hosts_line("127.0.0.1 x", line_number)
