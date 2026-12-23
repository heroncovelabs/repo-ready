from __future__ import annotations

from pathlib import Path

import pytest

from repo_ready.resolv_conf_option_parser_a23p1_d23m2_003 import (
    ResolvConf,
    ResolvConfError,
    parse_resolv_conf,
    read_resolv_conf,
)


def test_empty_text_gives_defaults() -> None:
    assert parse_resolv_conf("") == ResolvConf()


def test_blank_and_comment_only_lines_are_ignored() -> None:
    text = "\n   \n# comment\n; another\n\t\n"
    assert parse_resolv_conf(text) == ResolvConf()


def test_nameservers_keep_file_order_and_are_normalised() -> None:
    text = "nameserver 192.0.2.1\nnameserver 2001:DB8::0001\n"
    result = parse_resolv_conf(text)
    assert result.nameservers == ("192.0.2.1", "2001:db8::1")


def test_inline_comment_after_nameserver_is_dropped() -> None:
    result = parse_resolv_conf("nameserver 10.0.0.1 # primary\n")
    assert result.nameservers == ("10.0.0.1",)


def test_crlf_line_endings_are_accepted() -> None:
    result = parse_resolv_conf("nameserver 10.0.0.1\r\nsearch Example.COM\r\n")
    assert result.nameservers == ("10.0.0.1",)
    assert result.search == ("example.com",)


def test_search_domains_lowercased_and_trailing_dot_removed() -> None:
    result = parse_resolv_conf("search Example.COM. corp.example.com\n")
    assert result.search == ("example.com", "corp.example.com")
    assert result.domain is None


def test_domain_directive_sets_domain_and_search_list() -> None:
    result = parse_resolv_conf("domain Corp.Example\n")
    assert result.domain == "corp.example"
    assert result.search == ("corp.example",)


def test_search_after_domain_wins() -> None:
    result = parse_resolv_conf("domain a.com\nsearch b.com c.com\n")
    assert result.domain is None
    assert result.search == ("b.com", "c.com")


def test_domain_after_search_wins() -> None:
    result = parse_resolv_conf("search b.com\ndomain a.com\n")
    assert result.domain == "a.com"
    assert result.search == ("a.com",)


def test_numeric_options_parsed_as_ints() -> None:
    result = parse_resolv_conf("options ndots:5 timeout:2 attempts:3\n")
    assert result.ndots == 5
    assert result.timeout == 2
    assert result.attempts == 3


def test_flag_options_collected_as_set() -> None:
    result = parse_resolv_conf("options rotate edns0\noptions rotate\n")
    assert result.flags == frozenset({"rotate", "edns0"})


def test_unknown_options_kept_verbatim_in_order() -> None:
    result = parse_resolv_conf("options foo bar:1 rotate\n")
    assert result.unknown_options == ("foo", "bar:1")
    assert result.flags == frozenset({"rotate"})


def test_later_numeric_option_overrides_earlier() -> None:
    result = parse_resolv_conf("options ndots:2\noptions ndots:4\n")
    assert result.ndots == 4


def test_unset_options_are_none() -> None:
    result = parse_resolv_conf("nameserver 1.1.1.1\n")
    assert result.ndots is None
    assert result.timeout is None
    assert result.attempts is None
    assert result.flags == frozenset()


def test_full_realistic_file() -> None:
    text = (
        "# generated\n"
        "search corp.example example.com\n"
        "nameserver 10.0.0.2\n"
        "nameserver 10.0.0.3\n"
        "options timeout:1 attempts:2 ndots:1 single-request\n"
    )
    result = parse_resolv_conf(text)
    assert result == ResolvConf(
        nameservers=("10.0.0.2", "10.0.0.3"),
        search=("corp.example", "example.com"),
        domain=None,
        ndots=1,
        timeout=1,
        attempts=2,
        flags=frozenset({"single-request"}),
        unknown_options=(),
    )


def test_parsing_is_deterministic() -> None:
    text = "nameserver 1.1.1.1\nsearch a.test\noptions rotate ndots:3\n"
    assert parse_resolv_conf(text) == parse_resolv_conf(text)


@pytest.mark.parametrize("value", [0, 15])
def test_ndots_boundaries_accepted(value: int) -> None:
    assert parse_resolv_conf(f"options ndots:{value}\n").ndots == value


@pytest.mark.parametrize("value", [1, 30])
def test_timeout_boundaries_accepted(value: int) -> None:
    assert parse_resolv_conf(f"options timeout:{value}\n").timeout == value


@pytest.mark.parametrize("value", [1, 5])
def test_attempts_boundaries_accepted(value: int) -> None:
    assert parse_resolv_conf(f"options attempts:{value}\n").attempts == value


@pytest.mark.parametrize(
    "line",
    [
        "options ndots:16",
        "options ndots:-1",
        "options ndots:",
        "options ndots",
        "options ndots:abc",
        "options timeout:0",
        "options timeout:31",
        "options attempts:0",
        "options attempts:6",
    ],
)
def test_out_of_range_or_malformed_numeric_options_rejected(line: str) -> None:
    with pytest.raises(ResolvConfError):
        parse_resolv_conf(line + "\n")


def test_flag_with_value_rejected() -> None:
    with pytest.raises(ResolvConfError, match="takes no value"):
        parse_resolv_conf("options rotate:1\n")


@pytest.mark.parametrize(
    "line",
    [
        "nameserver",
        "nameserver 1.1.1.1 8.8.8.8",
        "nameserver 256.1.1.1",
        "nameserver example.com",
    ],
)
def test_invalid_nameserver_lines_rejected(line: str) -> None:
    with pytest.raises(ResolvConfError):
        parse_resolv_conf(line + "\n")


@pytest.mark.parametrize(
    "line",
    [
        "search",
        "search bad_domain",
        "search a..b",
        "search " + "a" * 64 + ".com",
        "search " + ".".join(["abcdefghi"] * 28) + ".com",
        "search -lead.com",
    ],
)
def test_invalid_search_lines_rejected(line: str) -> None:
    with pytest.raises(ResolvConfError):
        parse_resolv_conf(line + "\n")


def test_domain_with_two_names_rejected() -> None:
    with pytest.raises(ResolvConfError):
        parse_resolv_conf("domain a.com b.com\n")


def test_domain_without_name_rejected() -> None:
    with pytest.raises(ResolvConfError):
        parse_resolv_conf("domain\n")


def test_unknown_directive_rejected() -> None:
    with pytest.raises(ResolvConfError, match="unknown directive 'sortlist'"):
        parse_resolv_conf("sortlist 10.0.0.0\n")


def test_error_reports_line_number() -> None:
    with pytest.raises(ResolvConfError) as info:
        parse_resolv_conf("nameserver 1.1.1.1\n\nbogus\n")
    assert info.value.line_no == 3
    assert str(info.value).startswith("line 3:")


def test_non_string_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        parse_resolv_conf(None)  # type: ignore[arg-type]


def test_read_resolv_conf_reads_file(tmp_path: Path) -> None:
    path = tmp_path / "resolv.conf"
    path.write_text("nameserver 9.9.9.9\nsearch lab.test\n", encoding="utf-8")
    result = read_resolv_conf(path)
    assert result.nameservers == ("9.9.9.9",)
    assert result.search == ("lab.test",)


def test_read_resolv_conf_missing_file_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        read_resolv_conf(tmp_path / "missing.conf")
