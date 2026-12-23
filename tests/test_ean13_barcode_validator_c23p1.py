import pytest

from repo_ready.ean13_barcode_validator_c23p1 import (
    BarcodeError,
    complete_ean13,
    complete_upca,
    compute_ean13_check_digit,
    compute_upca_check_digit,
    is_valid_ean13,
    is_valid_upca,
    upca_to_ean13,
    validate_ean13,
    validate_upca,
)

VALID_EAN13 = ["4006381333931", "5901234123457", "9780306406157", "0000000000000"]
VALID_UPCA = ["036000291452", "012345678905", "042100005264", "000000000000"]


@pytest.mark.parametrize("code", VALID_EAN13)
def test_valid_ean13_codes(code: str) -> None:
    assert validate_ean13(code) == code
    assert is_valid_ean13(code) is True
    assert compute_ean13_check_digit(code[:-1]) == int(code[-1])
    assert complete_ean13(code[:-1]) == code


@pytest.mark.parametrize("code", VALID_UPCA)
def test_valid_upca_codes(code: str) -> None:
    assert validate_upca(code) == code
    assert is_valid_upca(code) is True
    assert compute_upca_check_digit(code[:-1]) == int(code[-1])
    assert complete_upca(code[:-1]) == code


def test_check_digit_zero_when_sum_is_multiple_of_ten() -> None:
    # 3*5 + 1*5 = 20 -> check digit 0 rather than 10.
    assert compute_upca_check_digit("00000000055") == 0
    assert compute_ean13_check_digit("000000000055") == 0


def test_check_digit_nine() -> None:
    # Weighted sum 1 -> check digit 9.
    assert compute_ean13_check_digit("000000000010") == 9
    assert compute_upca_check_digit("00000000010") == 9


def test_check_digit_is_deterministic() -> None:
    results = {compute_ean13_check_digit("400638133393") for _ in range(5)}
    assert results == {1}


def test_upca_is_ean13_with_leading_zero() -> None:
    for code in VALID_UPCA:
        ean = upca_to_ean13(code)
        assert ean == "0" + code
        assert is_valid_ean13(ean)
        assert compute_ean13_check_digit("0" + code[:-1]) == compute_upca_check_digit(
            code[:-1]
        )


@pytest.mark.parametrize(
    "code", ["4006381333932", "5901234123450", "9780306406158", "4006381333913"]
)
def test_ean13_wrong_check_digit(code: str) -> None:
    assert is_valid_ean13(code) is False
    with pytest.raises(BarcodeError, match="expected"):
        validate_ean13(code)


@pytest.mark.parametrize("code", ["036000291453", "012345678900", "306000291452"])
def test_upca_wrong_check_digit(code: str) -> None:
    assert is_valid_upca(code) is False
    with pytest.raises(BarcodeError, match="expected"):
        validate_upca(code)


@pytest.mark.parametrize(
    "code",
    ["", "400638133393", "40063813339311", "036000291452"],
)
def test_ean13_wrong_length(code: str) -> None:
    assert is_valid_ean13(code) is False
    with pytest.raises(BarcodeError):
        validate_ean13(code)


@pytest.mark.parametrize("code", ["", "03600029145", "0036000291452", "4006381333931"])
def test_upca_wrong_length(code: str) -> None:
    assert is_valid_upca(code) is False
    with pytest.raises(BarcodeError):
        validate_upca(code)


@pytest.mark.parametrize(
    "code",
    [
        "400638133393A",
        " 400638133931",
        "4006381333931 ",
        "400-638133393",
        "+400638133393",
        "٤006381333931",  # Arabic-Indic digit four
        "４006381333931",  # fullwidth digit four
        "400638133393¹",  # superscript one
    ],
)
def test_ean13_non_digit_characters(code: str) -> None:
    assert is_valid_ean13(code) is False
    with pytest.raises(BarcodeError, match="ASCII digits"):
        validate_ean13(code)


@pytest.mark.parametrize("code", ["03600029145X", "036000 91452", "-36000291452"])
def test_upca_non_digit_characters(code: str) -> None:
    assert is_valid_upca(code) is False
    with pytest.raises(BarcodeError, match="ASCII digits"):
        validate_upca(code)


@pytest.mark.parametrize("value", [None, 4006381333931, 4.0, b"4006381333931", ["4"]])
def test_non_string_input_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError, match="must be a str"):
        validate_ean13(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a str"):
        validate_upca(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_ean13_check_digit(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        complete_upca(value)  # type: ignore[arg-type]
    assert is_valid_ean13(value) is False  # type: ignore[arg-type]
    assert is_valid_upca(value) is False  # type: ignore[arg-type]


@pytest.mark.parametrize("payload", ["", "40063813339", "4006381333931", "40063813339X"])
def test_ean13_payload_errors(payload: str) -> None:
    with pytest.raises(BarcodeError, match="EAN-13 payload"):
        compute_ean13_check_digit(payload)
    with pytest.raises(BarcodeError):
        complete_ean13(payload)


@pytest.mark.parametrize("payload", ["", "0360002914", "036000291452", "0360002914X"])
def test_upca_payload_errors(payload: str) -> None:
    with pytest.raises(BarcodeError, match="UPC-A payload"):
        compute_upca_check_digit(payload)
    with pytest.raises(BarcodeError):
        complete_upca(payload)


def test_upca_to_ean13_rejects_invalid_upca() -> None:
    with pytest.raises(BarcodeError):
        upca_to_ean13("036000291453")
    with pytest.raises(BarcodeError):
        upca_to_ean13("4006381333931")


def test_barcode_error_is_value_error() -> None:
    assert issubclass(BarcodeError, ValueError)


def test_error_message_reports_expected_digit() -> None:
    with pytest.raises(BarcodeError) as excinfo:
        validate_ean13("4006381333930")
    assert str(excinfo.value) == (
        "EAN-13 code '4006381333930' has check digit 0, expected 1"
    )
