import pytest

from repo_ready.ean13_barcode_validator_n23p1 import (
    BarcodeError,
    complete_ean13,
    complete_upca,
    ean13_check_digit,
    is_valid_ean13,
    is_valid_upca,
    upca_check_digit,
    upca_to_ean13,
    validate_ean13,
    validate_upca,
)

VALID_EAN13 = ["4006381333931", "9780306406157", "5901234123457", "0000000000000"]
VALID_UPCA = ["036000291452", "012345678905", "042100005264", "000000000000"]


@pytest.mark.parametrize("code", VALID_EAN13)
def test_ean13_check_digit_matches_known_codes(code: str) -> None:
    assert ean13_check_digit(code[:-1]) == int(code[-1])
    assert complete_ean13(code[:-1]) == code


@pytest.mark.parametrize("code", VALID_UPCA)
def test_upca_check_digit_matches_known_codes(code: str) -> None:
    assert upca_check_digit(code[:-1]) == int(code[-1])
    assert complete_upca(code[:-1]) == code


def test_check_digit_zero_when_sum_is_multiple_of_ten() -> None:
    assert ean13_check_digit("000000000000") == 0
    assert upca_check_digit("00000000000") == 0
    assert ean13_check_digit("400638133393") == 1
    assert ean13_check_digit("123456789012") == 8


def test_check_digit_is_deterministic() -> None:
    results = {complete_ean13("590123412345") for _ in range(5)}
    assert results == {"5901234123457"}


@pytest.mark.parametrize("code", VALID_EAN13)
def test_validate_ean13_accepts_valid_codes(code: str) -> None:
    assert validate_ean13(code) == code
    assert is_valid_ean13(code) is True


@pytest.mark.parametrize("code", VALID_UPCA)
def test_validate_upca_accepts_valid_codes(code: str) -> None:
    assert validate_upca(code) == code
    assert is_valid_upca(code) is True


@pytest.mark.parametrize("code", VALID_UPCA)
def test_upca_to_ean13_produces_valid_ean13(code: str) -> None:
    converted = upca_to_ean13(code)
    assert converted == "0" + code
    assert is_valid_ean13(converted)


@pytest.mark.parametrize(
    "code, expected",
    [("4006381333932", 1), ("9780306406150", 7), ("5901234123450", 7)],
)
def test_validate_ean13_rejects_wrong_check_digit(code: str, expected: int) -> None:
    with pytest.raises(BarcodeError, match=f"expected {expected}"):
        validate_ean13(code)
    assert is_valid_ean13(code) is False


def test_validate_upca_rejects_wrong_check_digit() -> None:
    with pytest.raises(BarcodeError, match="has check digit 3, expected 2"):
        validate_upca("036000291453")
    assert is_valid_upca("036000291453") is False


def test_single_digit_transposition_is_detected() -> None:
    # Swapping two adjacent digits with different weights changes the checksum.
    assert not is_valid_ean13("4006383133931")


def test_upca_is_not_a_valid_ean13_and_vice_versa() -> None:
    assert is_valid_ean13("036000291452") is False
    assert is_valid_upca("4006381333931") is False


@pytest.mark.parametrize(
    "code",
    ["", "400638133393", "40063813339311", "400638133393a", " 4006381333931",
     "4006381333931\n", "4006-38133393", "+400638133393", "４００６３８１３３３９３１"],
)
def test_validate_ean13_rejects_malformed_input(code: str) -> None:
    with pytest.raises(BarcodeError):
        validate_ean13(code)
    assert is_valid_ean13(code) is False


@pytest.mark.parametrize(
    "code", ["", "03600029145", "0360002914521", "03600029145x", "٠٣٦٠٠٠٢٩١٤٥٢"]
)
def test_validate_upca_rejects_malformed_input(code: str) -> None:
    with pytest.raises(BarcodeError):
        validate_upca(code)
    assert is_valid_upca(code) is False


def test_non_ascii_digits_are_rejected_with_clear_message() -> None:
    with pytest.raises(BarcodeError, match="ASCII digits"):
        ean13_check_digit("40063813339²")


@pytest.mark.parametrize("payload", ["", "40063813339", "4006381333931", "40063813339x"])
def test_ean13_check_digit_rejects_bad_payload(payload: str) -> None:
    with pytest.raises(BarcodeError):
        ean13_check_digit(payload)
    with pytest.raises(BarcodeError):
        complete_ean13(payload)


@pytest.mark.parametrize("payload", ["", "0360002914", "036000291452", "0360002914x"])
def test_upca_check_digit_rejects_bad_payload(payload: str) -> None:
    with pytest.raises(BarcodeError):
        upca_check_digit(payload)
    with pytest.raises(BarcodeError):
        complete_upca(payload)


def test_length_error_message_reports_actual_length() -> None:
    with pytest.raises(BarcodeError, match="exactly 13 digits, got 5"):
        validate_ean13("12345")


@pytest.mark.parametrize("value", [None, 4006381333931, b"4006381333931", ["4"]])
def test_non_string_input_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError, match="must be a str"):
        validate_ean13(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        upca_check_digit(value)  # type: ignore[arg-type]
    assert is_valid_ean13(value) is False  # type: ignore[arg-type]
    assert is_valid_upca(value) is False  # type: ignore[arg-type]


def test_upca_to_ean13_rejects_invalid_upca() -> None:
    with pytest.raises(BarcodeError):
        upca_to_ean13("036000291453")
    with pytest.raises(BarcodeError):
        upca_to_ean13("4006381333931")


def test_barcode_error_is_value_error() -> None:
    assert issubclass(BarcodeError, ValueError)
