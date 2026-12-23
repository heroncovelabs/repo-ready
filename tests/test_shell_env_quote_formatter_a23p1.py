"""Tests for the POSIX environment export formatter."""

from __future__ import annotations

import shlex

import pytest

from repo_ready.shell_env_quote_formatter_a23p1 import (
    format_export,
    format_exports,
    is_valid_env_name,
    quote_value,
    validate_env_name,
)


@pytest.mark.parametrize("name", ["A", "a", "_", "_1", "PATH", "my_Var9", "__X__"])
def test_valid_names(name: str) -> None:
    assert is_valid_env_name(name) is True
    assert validate_env_name(name) == name


@pytest.mark.parametrize(
    "name",
    ["", "1A", "A-B", "A B", "A.B", "A=B", "$A", "A;rm", " A", "A\n", "É", "A\u0661"],
)
def test_invalid_names(name: str) -> None:
    assert is_valid_env_name(name) is False
    with pytest.raises(ValueError, match="invalid POSIX variable name"):
        validate_env_name(name)
    with pytest.raises(ValueError):
        format_export(name, "x")


@pytest.mark.parametrize("name", [None, 1, b"A"])
def test_non_string_name(name: object) -> None:
    with pytest.raises(TypeError, match="variable name must be a str"):
        is_valid_env_name(name)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        validate_env_name(name)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", "''"),
        ("plain", "'plain'"),
        ("two words", "'two words'"),
        ("$HOME `id` $(id) \\n !", "'$HOME `id` $(id) \\n !'"),
        ('say "hi"', "'say \"hi\"'"),
        ("it's", "'it'\\''s'"),
        ("'", "''\\'''"),
        ("''", "''\\'''\\'''"),
        ("a\nb\tc", "'a\nb\tc'"),
        ("héllo ☃", "'héllo ☃'"),
    ],
)
def test_quote_value(value: str, expected: str) -> None:
    assert quote_value(value) == expected
    assert shlex.split(quote_value(value)) == [value]


@pytest.mark.parametrize("value", [None, 1, b"x"])
def test_non_string_value(value: object) -> None:
    with pytest.raises(TypeError, match="value must be a str"):
        quote_value(value)  # type: ignore[arg-type]


def test_nul_value_rejected_without_leaking_value() -> None:
    with pytest.raises(ValueError, match="NUL") as excinfo:
        format_export("TOKEN", "secret\0tail")
    assert "secret" not in str(excinfo.value)


def test_format_export() -> None:
    assert format_export("GREETING", "it's me") == "export GREETING='it'\\''s me'"


def test_format_exports_sorted_and_newline_terminated() -> None:
    expected = "export A='1'\nexport B=''\nexport _C='x y'\n"
    assert format_exports({"_C": "x y", "B": "", "A": "1"}) == expected
    assert format_exports({"A": "1", "B": "", "_C": "x y"}) == expected


def test_format_exports_empty() -> None:
    assert format_exports({}) == ""


@pytest.mark.parametrize("variables", [None, [("A", "1")], "A=1"])
def test_format_exports_requires_mapping(variables: object) -> None:
    with pytest.raises(TypeError, match="variables must be a mapping"):
        format_exports(variables)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("variables", "error"),
    [
        ({"A": "1", "2B": "2"}, ValueError),
        ({"A": "1", 2: "2"}, TypeError),
        ({"A": "1", "B": 2}, TypeError),
        ({"A": "\0"}, ValueError),
    ],
)
def test_format_exports_errors(variables: dict, error: type[Exception]) -> None:
    with pytest.raises(error):
        format_exports(variables)
