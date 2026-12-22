import shutil
import subprocess

import pytest

from repo_ready.shell_env_quote_formatter import (
    format_export_line,
    format_export_lines,
    is_valid_name,
    quote_value,
    validate_name,
)

SH = shutil.which("sh")


# --- quote_value -----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", "''"),
        ("plain", "'plain'"),
        ("with space", "'with space'"),
        ("$HOME `id` $(whoami)", "'$HOME `id` $(whoami)'"),
        ("back\\slash", "'back\\slash'"),
        ("double\"quote", "'double\"quote'"),
        ("glob*?[x]", "'glob*?[x]'"),
        ("tab\tnewline\n", "'tab\tnewline\n'"),
        ("semi;pipe|amp&", "'semi;pipe|amp&'"),
    ],
)
def test_quote_value_wraps_in_single_quotes(value: str, expected: str) -> None:
    assert quote_value(value) == expected


def test_single_quote_is_escaped_with_close_double_quote_reopen() -> None:
    assert quote_value("it's") == "'it'\"'\"'s'"


def test_only_single_quotes() -> None:
    assert quote_value("'") == "''\"'\"''"
    assert quote_value("''") == "''\"'\"''\"'\"''"


def test_leading_and_trailing_single_quotes() -> None:
    assert quote_value("'edge'") == "''\"'\"'edge'\"'\"''"


def test_quote_value_is_deterministic() -> None:
    value = "a'b$c"
    assert quote_value(value) == quote_value(value)


def test_quote_value_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        quote_value(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        quote_value(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        quote_value(b"bytes")  # type: ignore[arg-type]


def test_quote_value_rejects_nul() -> None:
    with pytest.raises(ValueError, match="NUL"):
        quote_value("a\x00b")


# --- name validation -------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["A", "_", "_x", "PATH", "x1", "MY_VAR_2", "lower_case", "__double__"],
)
def test_valid_names_are_accepted(name: str) -> None:
    assert is_valid_name(name)
    assert validate_name(name) == name


@pytest.mark.parametrize(
    "name",
    [
        "",
        "1ABC",
        "9",
        "has-dash",
        "has.dot",
        "has space",
        "trailing\n",
        "\nleading",
        "a=b",
        "é",
        "naïve",
        "A\x00",
        "$HOME",
        "NAME;rm",
    ],
)
def test_invalid_names_are_rejected(name: str) -> None:
    assert not is_valid_name(name)
    with pytest.raises(ValueError, match="invalid POSIX variable name"):
        validate_name(name)


def test_shell_keywords_are_valid_posix_names() -> None:
    # Reserved words are syntactically valid names; the quoting keeps them safe.
    assert is_valid_name("export")
    assert validate_name("export") == "export"


def test_is_valid_name_is_false_for_non_strings() -> None:
    assert not is_valid_name(None)  # type: ignore[arg-type]
    assert not is_valid_name(1)  # type: ignore[arg-type]
    assert not is_valid_name(b"NAME")  # type: ignore[arg-type]


def test_validate_name_rejects_non_string_with_type_error() -> None:
    with pytest.raises(TypeError):
        validate_name(None)  # type: ignore[arg-type]


def test_validate_name_error_shows_offending_name() -> None:
    with pytest.raises(ValueError, match=r"'1BAD'"):
        validate_name("1BAD")


# --- format_export_line ----------------------------------------------------


def test_format_export_line_basic() -> None:
    assert format_export_line("PATH", "/usr/bin:/bin") == "export PATH='/usr/bin:/bin'\n"


def test_format_export_line_empty_value() -> None:
    assert format_export_line("EMPTY", "") == "export EMPTY=''\n"


def test_format_export_line_escapes_value() -> None:
    assert format_export_line("GREETING", "it's $5") == "export GREETING='it'\"'\"'s $5'\n"


def test_format_export_line_rejects_invalid_name_before_value() -> None:
    with pytest.raises(ValueError):
        format_export_line("bad-name", "x")


def test_format_export_line_rejects_nul_value() -> None:
    with pytest.raises(ValueError):
        format_export_line("OK", "x\x00")


def test_format_export_line_rejects_non_string_name() -> None:
    with pytest.raises(TypeError):
        format_export_line(None, "x")  # type: ignore[arg-type]


# --- format_export_lines ---------------------------------------------------


def test_empty_mapping_yields_empty_string() -> None:
    assert format_export_lines({}) == ""
    assert format_export_lines([]) == ""


def test_mapping_is_sorted_by_name() -> None:
    result = format_export_lines({"ZED": "z", "ALPHA": "a", "MID": "m"})
    assert result == "export ALPHA='a'\nexport MID='m'\nexport ZED='z'\n"


def test_pairs_are_sorted_by_name() -> None:
    result = format_export_lines([("B", "2"), ("A", "1")])
    assert result == "export A='1'\nexport B='2'\n"


def test_output_is_independent_of_input_order() -> None:
    forward = format_export_lines([("A", "1"), ("B", "2"), ("C", "3")])
    backward = format_export_lines([("C", "3"), ("B", "2"), ("A", "1")])
    assert forward == backward


def test_accepts_generator_of_pairs() -> None:
    result = format_export_lines((n, v) for n, v in [("X", "1")])
    assert result == "export X='1'\n"


def test_duplicate_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate variable name: 'A'"):
        format_export_lines([("A", "1"), ("B", "2"), ("A", "3")])


def test_invalid_name_in_bulk_is_rejected() -> None:
    with pytest.raises(ValueError, match="invalid POSIX variable name"):
        format_export_lines({"GOOD": "1", "BAD NAME": "2"})


def test_non_string_name_in_bulk_is_rejected() -> None:
    with pytest.raises(TypeError):
        format_export_lines([(None, "1")])  # type: ignore[list-item]


def test_non_string_value_in_bulk_is_rejected() -> None:
    with pytest.raises(TypeError):
        format_export_lines({"NUM": 1})  # type: ignore[dict-item]


def test_nul_value_in_bulk_is_rejected() -> None:
    with pytest.raises(ValueError):
        format_export_lines({"OK": "fine", "BAD": "a\x00"})


def test_bulk_output_ends_with_newline_per_line() -> None:
    result = format_export_lines({"A": "1", "B": "2"})
    assert result.endswith("\n")
    assert result.count("\n") == 2


def test_bulk_is_deterministic() -> None:
    variables = {"K2": "v'2", "K1": "v$1", "K3": ""}
    assert format_export_lines(variables) == format_export_lines(variables)


# --- shell round-trip -------------------------------------------------------


def _shell_value(script: str) -> str:
    """Run ``script`` under POSIX sh and return its stdout without the newline."""
    assert SH is not None
    completed = subprocess.run(
        [SH, "-c", script],
        capture_output=True,
        check=True,
        timeout=10,
    )
    return completed.stdout.decode("utf-8")


@pytest.mark.skipif(SH is None, reason="POSIX sh not available")
@pytest.mark.parametrize(
    "value",
    [
        "",
        "plain",
        "with space",
        "$HOME",
        "$(echo injected)",
        "`echo injected`",
        "it's",
        "'''",
        "back\\slash",
        "semi;colon && pipe | amp &",
        "glob*?[abc]",
        "line one\nline two",
        "tab\there",
        "\"double\" 'single'",
        "~tilde",
    ],
)
def test_sh_round_trip_preserves_value(value: str) -> None:
    line = format_export_line("ROUND_TRIP", value)
    script = line + 'printf "%s" "$ROUND_TRIP"'
    assert _shell_value(script) == value
