"""Tests for the ISO 9362 BIC/SWIFT code parser."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.bic_swift_code_parser_n23p1 import (
    Bic,
    BicError,
    is_valid_bic,
    parse_bic,
)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("DEUTDEFF", Bic("DEUT", "DE", "FF", None)),
        ("DEUTDEFF500", Bic("DEUT", "DE", "FF", "500")),
        ("NEDSZAJJXXX", Bic("NEDS", "ZA", "JJ", "XXX")),
        ("CHASUS33", Bic("CHAS", "US", "33", None)),
        ("A1B2GB0Z9Y8", Bic("A1B2", "GB", "0Z", "9Y8")),
        ("12345678", None),
    ],
)
def test_parse_and_validity(code: str, expected: Bic | None) -> None:
    if expected is None:
        # Digits are not allowed in the country code (positions 5-6).
        with pytest.raises(BicError, match="country code"):
            parse_bic(code)
        assert is_valid_bic(code) is False
    else:
        assert parse_bic(code) == expected
        assert is_valid_bic(code) is True


def test_parsing_is_deterministic() -> None:
    assert parse_bic("DEUTDEFF500") == parse_bic("DEUTDEFF500")


def test_result_is_immutable() -> None:
    bic = parse_bic("DEUTDEFF")
    with pytest.raises(dataclasses.FrozenInstanceError):
        bic.bank_code = "XXXX"  # type: ignore[misc]


@pytest.mark.parametrize("length", [0, 1, 7, 9, 10, 12])
def test_invalid_length(length: int) -> None:
    code = "DEUTDEFF5000"[:length]
    with pytest.raises(BicError, match=f"8 or 11 characters long, got {length}$"):
        parse_bic(code)
    assert is_valid_bic(code) is False


@pytest.mark.parametrize(
    ("code", "field"),
    [
        ("DE-TDEFF", "bank code"),
        (" DEUTDEF", "bank code"),
        ("deutDEFF", "bank code"),
        ("DEUTD1FF", "country code"),
        ("DEUTdeFF", "country code"),
        ("DEUTDEf!", "location code"),
        ("DEUTDEF ", "location code"),
        ("DEUTDEF\n", "location code"),
        ("DEUTDEFF5-0", "branch code"),
        ("DEUTDEFFxxx", "branch code"),
        ("DEUTDEFF   ", "branch code"),
        # Non-ASCII letters and digits are rejected.
        ("D\u00c9UTDEFF", "bank code"),
        ("DEUTDEF\u0663", "location code"),
        ("DEUTDEFF50\uff10", "branch code"),
    ],
)
def test_invalid_characters(code: str, field: str) -> None:
    with pytest.raises(BicError, match=f"BIC {field} must contain only"):
        parse_bic(code)
    assert is_valid_bic(code) is False


def test_first_invalid_field_is_reported() -> None:
    with pytest.raises(BicError, match="bank code"):
        parse_bic("de-t12!!")


def test_error_is_a_value_error() -> None:
    with pytest.raises(ValueError):
        parse_bic("BAD")


@pytest.mark.parametrize("value", [None, 12345678, b"DEUTDEFF", ["DEUTDEFF"]])
@pytest.mark.parametrize("function", [parse_bic, is_valid_bic])
def test_non_string_input(function, value: object) -> None:
    with pytest.raises(TypeError, match="BIC must be a str"):
        function(value)
