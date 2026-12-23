import shlex

import pytest

from repo_ready.shell_env_quote_formatter_c23p1 import (
    format_export_line,
    is_valid_env_name,
    quote_posix,
)


@pytest.mark.parametrize(
    "name",
    ["A", "_", "PATH", "_private", "var_1", "lower", "MiXeD9", "a" * 200],
)
def test_valid_names_are_accepted(name: str) -> None:
    assert is_valid_env_name(name) is True


@pytest.mark.parametrize(
    "name",
    [
        "",
        "1VAR",
        "9",
        "FOO-BAR",
        "FOO BAR",
        "FOO.BAR",
        "FOO=BAR",
        "FOO\n",
        "\nFOO",
        "FOO\x00",
        "fü",
        "$FOO",
        "FOO;rm",
        "a/b",
    ],
)
def test_invalid_names_are_rejected(name: str) -> None:
    assert is_valid_env_name(name) is False


@pytest.mark.parametrize("bad", [None, 1, b"FOO", ["FOO"]])
def test_name_check_rejects_non_str(bad: object) -> None:
    with pytest.raises(TypeError):
        is_valid_env_name(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value, expected",
    [
        ("", "''"),
        ("plain", "'plain'"),
        ("with space", "'with space'"),
        ("$HOME `id` \\n", "'$HOME `id` \\n'"),
        ("a\"b", "'a\"b'"),
        ("it's", "'it'\"'\"'s'"),
        ("'", "''\"'\"''"),
        ("''", "''\"'\"''\"'\"''"),
        ("line\nbreak", "'line\nbreak'"),
        ("tab\there", "'tab\there'"),
        ("ünï", "'ünï'"),
        ("*?[]{}~#!&|;<>()", "'*?[]{}~#!&|;<>()'"),
    ],
)
def test_quote_posix_known_outputs(value: str, expected: str) -> None:
    assert quote_posix(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "simple",
        "it's a 'test' with \"quotes\" and $vars",
        "back\\slash\\\\ and \\' tricky",
        "newline\nand\ttab",
        "'''",
        "$(rm -rf /); `echo hi` && true || false",
        "ünïcödé ✓",
    ],
)
def test_quote_posix_round_trips_through_shlex(value: str) -> None:
    quoted = quote_posix(value)
    assert shlex.split(quoted) == [value]


def test_quote_posix_is_deterministic() -> None:
    value = "x'y" * 10
    assert quote_posix(value) == quote_posix(value)


def test_quote_posix_rejects_non_str() -> None:
    for bad in (None, 1, b"bytes", ["a"]):
        with pytest.raises(TypeError):
            quote_posix(bad)  # type: ignore[arg-type]


def test_quote_posix_rejects_nul() -> None:
    with pytest.raises(ValueError):
        quote_posix("a\x00b")


def test_format_export_line_basic() -> None:
    assert format_export_line("PATH", "/usr/bin") == "export PATH='/usr/bin'"


def test_format_export_line_empty_value() -> None:
    assert format_export_line("EMPTY", "") == "export EMPTY=''"


def test_format_export_line_quotes_single_quote() -> None:
    line = format_export_line("GREETING", "it's me")
    assert line == "export GREETING='it'\"'\"'s me'"
    assert shlex.split(line.split("=", 1)[1]) == ["it's me"]


def test_format_export_line_does_not_expand_metacharacters() -> None:
    line = format_export_line("X", "$(touch /tmp/pwned)")
    assert line == "export X='$(touch /tmp/pwned)'"


def test_format_export_line_is_deterministic() -> None:
    assert format_export_line("A", "b") == format_export_line("A", "b")


@pytest.mark.parametrize("name", ["", "1X", "A-B", "A B", "A=B", "A\n", "é"])
def test_format_export_line_rejects_invalid_name(name: str) -> None:
    with pytest.raises(ValueError):
        format_export_line(name, "value")


def test_format_export_line_rejects_non_str_name() -> None:
    with pytest.raises(TypeError):
        format_export_line(None, "value")  # type: ignore[arg-type]


def test_format_export_line_rejects_non_str_value() -> None:
    with pytest.raises(TypeError):
        format_export_line("NAME", None)  # type: ignore[arg-type]


def test_format_export_line_rejects_nul_value() -> None:
    with pytest.raises(ValueError):
        format_export_line("NAME", "a\x00")
