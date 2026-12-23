import pytest

from repo_ready.ean13_barcode_validator_a23p1 import (
    BarcodeError,
    BarcodeResult,
    complete_ean13,
    complete_upca,
    compute_ean13_check_digit,
    compute_upca_check_digit,
    is_valid_ean13,
    is_valid_upca,
    upca_to_ean13,
    validate_barcode,
)

VALID_EAN13 = ["4006381333931", "5901234123457", "9780306406157", "0036000291452", "0000000000000"]
VALID_UPCA = ["036000291452", "012345678905", "042100005264", "000000000000"]


@pytest.mark.parametrize("code", VALID_EAN13)
def test_compute_ean13_check_digit_matches_known_codes(code: str) -> None:
    assert compute_ean13_check_digit(code[:-1]) == int(code[-1])


@pytest.mark.parametrize("code", VALID_UPCA)
def test_compute_upca_check_digit_matches_known_codes(code: str) -> None:
    assert compute_upca_check_digit(code[:-1]) == int(code[-1])


def test_check_digit_zero_when_sum_is_multiple_of_ten() -> None:
    # 1*3 + 7*1 = 10 -> check digit 0 (not 10).
    assert compute_upca_check_digit("00000000071") == 0
    assert compute_ean13_check_digit("000000000071") == 0


def test_check_digit_nine() -> None:
    assert compute_ean13_check_digit("000000000001") == 7
    assert compute_ean13_check_digit("000000000007") == 9
    assert compute_upca_check_digit("00000000007") == 9


@pytest.mark.parametrize("code", VALID_EAN13)
def test_complete_ean13_round_trips(code: str) -> None:
    assert complete_ean13(code[:-1]) == code


@pytest.mark.parametrize("code", VALID_UPCA)
def test_complete_upca_round_trips(code: str) -> None:
    assert complete_upca(code[:-1]) == code


@pytest.mark.parametrize("code", VALID_EAN13)
def test_is_valid_ean13_accepts_valid(code: str) -> None:
    assert is_valid_ean13(code) is True


@pytest.mark.parametrize("code", VALID_UPCA)
def test_is_valid_upca_accepts_valid(code: str) -> None:
    assert is_valid_upca(code) is True


@pytest.mark.parametrize("code", VALID_EAN13)
def test_is_valid_ean13_rejects_every_wrong_check_digit(code: str) -> None:
    for digit in "0123456789":
        if digit != code[-1]:
            assert is_valid_ean13(code[:-1] + digit) is False


@pytest.mark.parametrize("code", VALID_UPCA)
def test_is_valid_upca_rejects_every_wrong_check_digit(code: str) -> None:
    for digit in "0123456789":
        if digit != code[-1]:
            assert is_valid_upca(code[:-1] + digit) is False


def test_single_digit_substitution_is_detected() -> None:
    code = "4006381333931"
    for index in range(len(code) - 1):
        replacement = str((int(code[index]) + 1) % 10)
        assert is_valid_ean13(code[:index] + replacement + code[index + 1 :]) is False


def test_upca_and_prefixed_ean13_share_check_digit() -> None:
    for code in VALID_UPCA:
        assert is_valid_ean13("0" + code) is True
        assert compute_ean13_check_digit("0" + code[:-1]) == compute_upca_check_digit(code[:-1])


def test_upca_to_ean13() -> None:
    assert upca_to_ean13("036000291452") == "0036000291452"


def test_upca_to_ean13_rejects_bad_check_digit() -> None:
    with pytest.raises(BarcodeError, match="invalid check digit"):
        upca_to_ean13("036000291453")


def test_validate_barcode_detects_symbology() -> None:
    assert validate_barcode("036000291452") == BarcodeResult("036000291452", "UPC-A", True, 2)
    assert validate_barcode("4006381333931") == BarcodeResult("4006381333931", "EAN-13", True, 1)


def test_validate_barcode_reports_expected_digit_when_invalid() -> None:
    result = validate_barcode("4006381333930")
    assert result.valid is False
    assert result.expected_check_digit == 1
    assert result.symbology == "EAN-13"


def test_results_are_deterministic() -> None:
    assert [validate_barcode(c) for c in VALID_EAN13] == [validate_barcode(c) for c in VALID_EAN13]
    assert complete_ean13("400638133393") == complete_ean13("400638133393")


@pytest.mark.parametrize(
    ("func", "value"),
    [
        (compute_ean13_check_digit, "40063813339"),
        (compute_ean13_check_digit, "4006381333931"),
        (compute_upca_check_digit, "0360002914"),
        (compute_upca_check_digit, "036000291452"),
        (complete_ean13, ""),
        (complete_upca, "0360002914521"),
        (is_valid_ean13, "036000291452"),
        (is_valid_upca, "4006381333931"),
        (upca_to_ean13, "36000291452"),
        (validate_barcode, ""),
        (validate_barcode, "12345678901"),
        (validate_barcode, "12345678901234"),
    ],
)
def test_wrong_length_raises(func, value: str) -> None:
    with pytest.raises(BarcodeError, match="digits"):
        func(value)


@pytest.mark.parametrize(
    "value",
    [
        "40063813339A",
        "40063813339-",
        " 40063813339",
        "4006381333 3",
        "+40063813339",
        "4006381333.9",
        "40063813339١",  # ARABIC-INDIC DIGIT ONE
        "40063813339１",  # FULLWIDTH DIGIT ONE
    ],
)
def test_non_ascii_digit_characters_raise(value: str) -> None:
    with pytest.raises(BarcodeError, match="ASCII digits"):
        compute_ean13_check_digit(value)
    with pytest.raises(BarcodeError, match="ASCII digits"):
        is_valid_ean13(value + "0")
    with pytest.raises(BarcodeError, match="ASCII digits"):
        validate_barcode(value + "0")


def test_upca_non_digit_raises() -> None:
    with pytest.raises(BarcodeError, match="UPC-A code"):
        is_valid_upca("03600029145X")
    with pytest.raises(BarcodeError, match="UPC-A payload"):
        complete_upca("0360002914X")


@pytest.mark.parametrize("value", [None, 4006381333931, 4.0, b"4006381333931", ["4"] * 13])
def test_non_string_input_raises_type_error(value: object) -> None:
    for func in (compute_ean13_check_digit, compute_upca_check_digit, is_valid_ean13, is_valid_upca, validate_barcode):
        with pytest.raises(TypeError, match="must be a str"):
            func(value)  # type: ignore[arg-type]


def test_barcode_error_is_value_error() -> None:
    assert issubclass(BarcodeError, ValueError)
