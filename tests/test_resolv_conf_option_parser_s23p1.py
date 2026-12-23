import json
import sys

import pytest

from repo_ready.resolv_conf_option_parser_s23p1 import (
    FLAG_OPTIONS,
    ResolvConf,
    ResolvConfError,
    parse_resolv_conf,
    parse_resolv_conf_file,
)

SAMPLE = """\
# Generated file
; another comment
nameserver 192.0.2.1
nameserver 2001:db8::1
search example.com corp.example.com
options timeout:2 rotate ndots:5 attempts:3
"""


def test_parses_typical_file():
    result = parse_resolv_conf(SAMPLE)
    assert result.nameservers == ("192.0.2.1", "2001:db8::1")
    assert result.search == ("example.com", "corp.example.com")
    assert result.options == (("attempts", 3), ("ndots", 5), ("rotate", True), ("timeout", 2))
    assert result.unknown_options == ()
    assert result.unknown_directives == ()


@pytest.mark.parametrize("text", ["", "\n\n", "  \t\n", "# only\n; comments\n   # indented"])
def test_empty_input(text):
    assert parse_resolv_conf(text) == ResolvConf()


def test_whitespace_crlf_and_trailing_comments():
    text = "  nameserver\t10.0.0.1 # primary\r\nsearch a.test ; b.test\r\n"
    result = parse_resolv_conf(text)
    assert result.nameservers == ("10.0.0.1",)
    assert result.search == ("a.test",)


def test_comment_marker_inside_field_is_not_a_comment():
    assert parse_resolv_conf("search a#b").search == ("a#b",)


def test_nameservers_keep_order_duplicates_zone_and_spelling():
    addresses = ("fe80::1%eth0", "2001:DB8::1", "10.0.0.1", "10.0.0.1")
    text = "".join(f"nameserver {address}\n" for address in addresses)
    assert parse_resolv_conf(text).nameservers == addresses


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("search a.test b.test\ndomain c.test", ("c.test",)),
        ("domain c.test\nsearch a.test b.test", ("a.test", "b.test")),
        ("search a.test\nsearch b.test", ("b.test",)),
    ],
)
def test_last_search_or_domain_wins(text, expected):
    assert parse_resolv_conf(text).search == expected


def test_options_accumulate_and_last_integer_wins():
    text = "options ndots:1 rotate\noptions ndots:0 rotate timeout:999"
    assert parse_resolv_conf(text).options == (("ndots", 0), ("rotate", True), ("timeout", 999))


@pytest.mark.parametrize("flag", sorted(FLAG_OPTIONS))
def test_every_flag_is_typed(flag):
    assert parse_resolv_conf(f"options {flag}").options == ((flag, True),)


def test_unknown_options_and_directives_are_preserved_in_order():
    text = "options zzz foo:bar NDOTS:1\nsortlist 10.0.0.0/8\nlookup\noptions zzz"
    result = parse_resolv_conf(text)
    assert result.options == ()
    assert result.unknown_options == ("zzz", "foo:bar", "NDOTS:1", "zzz")
    assert result.unknown_directives == (("sortlist", ("10.0.0.0/8",)), ("lookup", ()))


def test_to_dict_is_stable_and_json_serialisable():
    result = parse_resolv_conf(SAMPLE + "options odd\nsortlist x\n")
    expected = {
        "nameservers": ["192.0.2.1", "2001:db8::1"],
        "search": ["example.com", "corp.example.com"],
        "options": {"attempts": 3, "ndots": 5, "rotate": True, "timeout": 2},
        "unknown_options": ["odd"],
        "unknown_directives": [["sortlist", ["x"]]],
    }
    assert result.to_dict() == expected
    assert json.dumps(result.to_dict()) == json.dumps(expected)


@pytest.mark.parametrize(
    "line",
    [
        "nameserver",
        "nameserver # none",
        "nameserver example.com",
        "nameserver 256.0.0.1",
        "nameserver 127.1",
        "nameserver 10.0.0.1 10.0.0.2",
        "domain",
        "domain a.test b.test",
        "search",
        "options",
        "options ndots",
        "options ndots:",
        "options ndots:-1",
        "options ndots:+1",
        "options ndots:1.5",
        "options timeout:abc",
        "options attempts:1:2",
        "options ndots:\u0662",
        "options rotate:1",
        "options rotate:",
        "search a\0b",
    ],
)
def test_invalid_lines_report_line_number(line):
    with pytest.raises(ResolvConfError) as excinfo:
        parse_resolv_conf(f"# header\n{line}\n")
    assert excinfo.value.line == 2
    assert str(excinfo.value).startswith("line 2: ")


@pytest.mark.skipif(
    not getattr(sys, "get_int_max_str_digits", lambda: 0)(),
    reason="interpreter has no integer digit limit",
)
def test_oversized_integer_is_rejected():
    digits = "9" * (sys.get_int_max_str_digits() + 1)
    with pytest.raises(ResolvConfError, match="line 1: "):
        parse_resolv_conf(f"options ndots:{digits}")


@pytest.mark.parametrize("value", [None, b"nameserver 10.0.0.1", 1])
def test_non_string_input_is_rejected(value):
    with pytest.raises(TypeError):
        parse_resolv_conf(value)


@pytest.mark.parametrize("as_str", [True, False])
def test_parse_file(tmp_path, as_str):
    path = tmp_path / "resolv.conf"
    path.write_bytes(SAMPLE.encode("utf-8"))
    target = str(path) if as_str else path
    assert parse_resolv_conf_file(target) == parse_resolv_conf(SAMPLE)


def test_parse_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_resolv_conf_file(tmp_path / "missing")


def test_parse_file_invalid_utf8(tmp_path):
    path = tmp_path / "resolv.conf"
    path.write_bytes(b"nameserver 10.0.0.1\nsearch \xff\n")
    with pytest.raises(ResolvConfError, match="line 2: invalid UTF-8"):
        parse_resolv_conf_file(path)
