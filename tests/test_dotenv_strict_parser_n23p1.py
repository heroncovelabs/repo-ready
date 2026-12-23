import os
from pathlib import Path

import pytest

from repo_ready.dotenv_strict_parser_n23p1 import (
    DotenvParseError,
    load_dotenv_file,
    parse_dotenv,
)


def test_parses_simple_assignments_in_order() -> None:
    result = parse_dotenv("B=2\nA=1\nC=3\n")
    assert result == {"B": "2", "A": "1", "C": "3"}
    assert list(result) == ["B", "A", "C"]


def test_empty_input_and_comment_only_input() -> None:
    assert parse_dotenv("") == {}
    assert parse_dotenv("\n\n   \n# just a comment\n  # indented comment\n") == {}


def test_whitespace_around_key_equals_and_value_is_ignored() -> None:
    assert parse_dotenv("  KEY   =   value  ") == {"KEY": "value"}


def test_export_prefix_is_accepted() -> None:
    assert parse_dotenv("export TOKEN=hunter2\nexport\tOTHER=x") == {
        "TOKEN": "hunter2",
        "OTHER": "x",
    }


def test_key_named_export_is_allowed() -> None:
    assert parse_dotenv("export=1") == {"export": "1"}


def test_empty_values() -> None:
    assert parse_dotenv("A=\nB=''\nC=\"\"\nD= # comment") == {
        "A": "",
        "B": "",
        "C": "",
        "D": "",
    }


def test_unquoted_value_keeps_inner_spaces_and_equals() -> None:
    assert parse_dotenv("URL=postgres://u@h/db?a=b&c=d\nMSG=hello  world") == {
        "URL": "postgres://u@h/db?a=b&c=d",
        "MSG": "hello  world",
    }


def test_unquoted_inline_comment_requires_preceding_whitespace() -> None:
    assert parse_dotenv("A=value # comment\nB=value\t# tab comment\nC=a#b") == {
        "A": "value",
        "B": "value",
        "C": "a#b",
    }
    assert parse_dotenv("D=#leading") == {"D": "#leading"}


def test_single_quoted_value_is_literal() -> None:
    result = parse_dotenv(r"A='  raw \n $HOME # not a comment \" '")
    assert result == {"A": r'  raw \n $HOME # not a comment \" '}


def test_double_quoted_value_preserves_spaces_and_hash() -> None:
    assert parse_dotenv('A="  padded # kept  "') == {"A": "  padded # kept  "}


def test_double_quoted_escapes() -> None:
    result = parse_dotenv(r'A="line1\nline2\ttab\rcr \"q\" back\\slash"')
    assert result == {"A": 'line1\nline2\ttab\rcr "q" back\\slash'}


def test_quotes_of_other_kind_inside_quoted_values() -> None:
    assert parse_dotenv("A=\"it's\"\nB='say \"hi\"'") == {"A": "it's", "B": 'say "hi"'}


def test_comment_after_closing_quote() -> None:
    assert parse_dotenv("A='x' # note\nB=\"y\"#tight") == {"A": "x", "B": "y"}


def test_crlf_and_cr_line_endings() -> None:
    assert parse_dotenv("A=1\r\nB=2\rC=3\r\n") == {"A": "1", "B": "2", "C": "3"}


def test_leading_bom_is_ignored() -> None:
    assert parse_dotenv("\N{ZERO WIDTH NO-BREAK SPACE}A=1") == {"A": "1"}


def test_keys_are_case_sensitive() -> None:
    assert parse_dotenv("key=1\nKEY=2") == {"key": "1", "KEY": "2"}


def test_underscore_and_digits_in_keys() -> None:
    assert parse_dotenv("_A1=x\nB_2_C=y") == {"_A1": "x", "B_2_C": "y"}


def test_output_is_deterministic() -> None:
    text = "Z=1\nA='2'\nM=\"3\"\n"
    assert parse_dotenv(text) == parse_dotenv(text)
    assert list(parse_dotenv(text)) == ["Z", "A", "M"]


def test_does_not_touch_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOTENV_STRICT_PROBE", raising=False)
    before = dict(os.environ)
    assert parse_dotenv("DOTENV_STRICT_PROBE=1") == {"DOTENV_STRICT_PROBE": "1"}
    assert dict(os.environ) == before
    assert "DOTENV_STRICT_PROBE" not in os.environ


def test_does_not_expand_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOTENV_STRICT_HOME", "/home/x")
    assert parse_dotenv('A=$DOTENV_STRICT_HOME\nB="${DOTENV_STRICT_HOME}"') == {
        "A": "$DOTENV_STRICT_HOME",
        "B": "${DOTENV_STRICT_HOME}",
    }


def test_duplicate_key_is_rejected_with_both_line_numbers() -> None:
    with pytest.raises(DotenvParseError) as excinfo:
        parse_dotenv("A=1\n# comment\nB=2\nA=3\n")
    assert excinfo.value.line_number == 4
    assert "duplicate key 'A'" in str(excinfo.value)
    assert "first defined on line 2" not in str(excinfo.value)
    assert "first defined on line 1" in str(excinfo.value)


def test_duplicate_key_with_identical_value_is_still_rejected() -> None:
    with pytest.raises(DotenvParseError, match="duplicate key"):
        parse_dotenv("A=1\nexport A=1")


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("JUSTAKEY", "expected KEY=VALUE"),
        ("export FOO", "expected KEY=VALUE"),
        ("FOO BAR=1", "expected KEY=VALUE"),
        ("=value", "invalid key ''"),
        ("1ABC=x", "invalid key '1ABC'"),
        ("A-B=x", "invalid key 'A-B'"),
        ("A.B=x", "invalid key 'A.B'"),
        ("A='open", "unterminated single-quoted value"),
        ('A="open', "unterminated double-quoted value"),
        ('A="ends with backslash\\', "unterminated double-quoted value"),
        ('A="escaped quote\\"', "unterminated double-quoted value"),
        ('A="bad \\x escape"', "unknown escape sequence '\\x'"),
        ("A='x' trailing", "unexpected text after closing quote: 'trailing'"),
        ('A="x"y', "unexpected text after closing quote: 'y'"),
        ("A=it's", "quote character in unquoted value"),
        ('A=say "hi"', "quote character in unquoted value"),
    ],
)
def test_invalid_lines_raise_with_reason(text: str, reason: str) -> None:
    with pytest.raises(DotenvParseError) as excinfo:
        parse_dotenv(text)
    assert excinfo.value.reason == reason
    assert excinfo.value.line_number == 1
    assert str(excinfo.value) == f"line 1: {reason}"


def test_error_reports_correct_line_number() -> None:
    with pytest.raises(DotenvParseError) as excinfo:
        parse_dotenv("A=1\r\n\r\n# c\r\nBROKEN\r\n")
    assert excinfo.value.line_number == 4


def test_parse_error_is_a_value_error() -> None:
    with pytest.raises(ValueError):
        parse_dotenv("nope")


@pytest.mark.parametrize("bad", [None, b"A=1", 42, ["A=1"]])
def test_non_string_input_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="text must be str"):
        parse_dotenv(bad)  # type: ignore[arg-type]


def test_load_dotenv_file_reads_utf8(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("# config\nNAME='café'\nexport PORT=8080\n", encoding="utf-8")
    assert load_dotenv_file(path) == {"NAME": "café", "PORT": "8080"}
    assert load_dotenv_file(str(path)) == {"NAME": "café", "PORT": "8080"}


def test_load_dotenv_file_propagates_parse_errors(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("A=1\nA=2\n", encoding="utf-8")
    with pytest.raises(DotenvParseError, match="duplicate key"):
        load_dotenv_file(path)


def test_load_dotenv_file_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dotenv_file(tmp_path / "missing.env")


def test_load_dotenv_file_rejects_non_path() -> None:
    with pytest.raises(TypeError, match="path must be str or Path"):
        load_dotenv_file(123)  # type: ignore[arg-type]
