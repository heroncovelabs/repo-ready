from __future__ import annotations

import pytest

from repo_ready.luhn_digit_codec_m23p1 import (
    append_check_digit,
    compute_check_digit,
    verify_check_digit,
)

FUNCTIONS = [append_check_digit, compute_check_digit, verify_check_digit]


@pytest.mark.parametrize(
    ("payload", "check_digit"),
    [
        ("7992739871", "3"),
        ("411111111111111", "1"),
        ("37828224631000", "5"),
        ("0", "0"),
        ("1", "8"),
        ("5", "9"),
        ("9", "1"),
        ("007", "5"),
        ("0000", "0"),
    ],
)
def test_generation_known_values(payload: str, check_digit: str) -> None:
    assert compute_check_digit(payload) == check_digit
    assert append_check_digit(payload) == payload + check_digit
    assert verify_check_digit(payload + check_digit) is True


@pytest.mark.parametrize(
    "number", ["79927398713", "4111111111111111", "378282246310005", "0", "18"]
)
def test_verify_accepts_valid_numbers(number: str) -> None:
    assert verify_check_digit(number) is True


@pytest.mark.parametrize("number", ["79927398710", "4111111111111112", "1", "81"])
def test_verify_rejects_wrong_check_digit(number: str) -> None:
    assert verify_check_digit(number) is False


def test_every_single_digit_substitution_is_detected() -> None:
    number = "79927398713"
    for index, original in enumerate(number):
        for replacement in "0123456789":
            if replacement != original:
                altered = number[:index] + replacement + number[index + 1 :]
                assert verify_check_digit(altered) is False


def test_zero_nine_transposition_is_a_known_blind_spot() -> None:
    assert verify_check_digit("091") is True
    assert verify_check_digit("901") is True


def test_long_input_is_supported_and_deterministic() -> None:
    payload = "1234567890" * 1000
    number = append_check_digit(payload)
    assert number == append_check_digit(payload)
    assert len(number) == len(payload) + 1
    assert verify_check_digit(number) is True


@pytest.mark.parametrize("function", FUNCTIONS)
def test_empty_string_is_rejected(function) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        function("")


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize(
    "value",
    [
        "12a4",
        " 1234",
        "1234 ",
        "1234\n",
        "12 34",
        "12-34",
        "+1234",
        "-1234",
        "12.34",
        "\u00b2",  # superscript two
        "\u0661\u0662",  # Arabic-Indic digits
        "\uff11\uff12",  # fullwidth digits
    ],
)
def test_non_digit_characters_are_rejected(function, value: str) -> None:
    with pytest.raises(ValueError, match="non-digit character"):
        function(value)


def test_error_reports_first_offending_character() -> None:
    with pytest.raises(ValueError, match="non-digit character 'x' at index 2"):
        compute_check_digit("12x4y")


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize("value", [None, 1234, 12.5, b"1234", ["1", "2"]])
def test_non_string_input_is_rejected(function, value: object) -> None:
    with pytest.raises(TypeError, match="expected a digit string"):
        function(value)
