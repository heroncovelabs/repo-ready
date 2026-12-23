import subprocess

import pytest

from repo_ready.shell_env_quote_formatter_a23p1_d23m2_142 import (
    format_export_line,
    is_valid_env_name,
    shell_single_quote,
    validate_env_name,
)


@pytest.mark.parametrize(
    "name",
    ["A", "_", "PATH", "_private", "HOME_2", "a1_b2", "x" * 64],
)
def test_valid_names_accepted(name):
    assert is_valid_env_name(name) is True
    assert validate_env_name(name) == name


@pytest.mark.parametrize(
    "name",
    ["", "1ABC", "9", "A-B", "A.B", "A B", "A=B", "A\n", "\nA", "é", "A$", "$A", "A/B"],
)
def test_invalid_names_rejected(name):
    assert is_valid_env_name(name) is False
    with pytest.raises(ValueError):
        validate_env_name(name)


@pytest.mark.parametrize("name", [None, 1, b"PATH", ["A"], 1.5])
def test_non_string_names_rejected(name):
    assert is_valid_env_name(name) is False
    with pytest.raises(TypeError):
        validate_env_name(name)


def test_empty_name_error_message():
    with pytest.raises(ValueError, match="must not be empty"):
        validate_env_name("")


def test_invalid_name_error_mentions_name():
    with pytest.raises(ValueError, match="'1A'"):
        validate_env_name("1A")


@pytest.mark.parametrize(
    "value, expected",
    [
        ("", "''"),
        ("plain", "'plain'"),
        ("two words", "'two words'"),
        ("$HOME `id` \\n", "'$HOME `id` \\n'"),
        ('"double"', "'\"double\"'"),
        ("line1\nline2", "'line1\nline2'"),
        ("it's", "'it'\"'\"'s'"),
        ("'", "''\"'\"''"),
        ("''", "''\"'\"''\"'\"''"),
    ],
)
def test_shell_single_quote_exact_output(value, expected):
    assert shell_single_quote(value) == expected


def test_shell_single_quote_rejects_non_string():
    with pytest.raises(TypeError):
        shell_single_quote(5)
    with pytest.raises(TypeError):
        shell_single_quote(None)


def test_shell_single_quote_rejects_nul():
    with pytest.raises(ValueError, match="NUL"):
        shell_single_quote("a\x00b")


@pytest.mark.parametrize(
    "value",
    ["", "it's", "'", "a $HOME `x` \"y\" \\z", "tab\tnew\nline", "''''"],
)
def test_shell_single_quote_round_trips_through_sh(value):
    quoted = shell_single_quote(value)
    result = subprocess.run(
        ["sh", "-c", f"printf '%s' {quoted}"],
        capture_output=True,
        check=True,
    )
    assert result.stdout.decode("utf-8") == value


def test_format_export_line_exact():
    assert format_export_line("GREETING", "hello") == "export GREETING='hello'"


def test_format_export_line_with_single_quote():
    assert format_export_line("GREETING", "it's") == "export GREETING='it'\"'\"'s'"


def test_format_export_line_empty_value():
    assert format_export_line("EMPTY", "") == "export EMPTY=''"


def test_format_export_line_rejects_invalid_name():
    with pytest.raises(ValueError):
        format_export_line("BAD-NAME", "x")
    with pytest.raises(ValueError):
        format_export_line("", "x")
    with pytest.raises(TypeError):
        format_export_line(None, "x")


def test_format_export_line_rejects_invalid_value():
    with pytest.raises(TypeError):
        format_export_line("OK", 3)
    with pytest.raises(ValueError):
        format_export_line("OK", "a\x00")


def test_format_export_line_is_deterministic():
    first = format_export_line("TOKEN", "a'b")
    second = format_export_line("TOKEN", "a'b")
    assert first == second
