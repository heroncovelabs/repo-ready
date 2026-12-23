import pytest

from repo_ready.ean13_barcode_validator_m23p1 import (
    InvalidBarcodeError,
    complete_ean13,
    complete_upca,
    compute_ean13_check_digit,
    compute_upca_check_digit,
    validate_ean13,
    validate_upca,
)

# Published, valid examples: (full code, data without check digit, check digit).
EAN13_EXAMPLES = [
    ("4006381333931", "400638133393", 1),
    ("9780306406157", "978030640615", 7),
    ("5901234123457", "590123412345", 7),
    ("0000000000000", "000000000000", 0),
]

UPCA_EXAMPLES = [
    ("036000291452", "03600029145", 2),
    ("012345678905", "01234567890", 5),
    ("000000000000", "00000000000", 0),
]


@pytest.mark.parametrize("code, data, check", EAN13_EXAMPLES)
def test_ean13_check_digit_matches_published_examples(code, data, check):
    assert compute_ean13_check_digit(data) == check
    assert complete_ean13(data) == code


@pytest.mark.parametrize("code, data, check", EAN13_EXAMPLES)
def test_valid_ean13_codes_validate(code, data, check):
    assert validate_ean13(code) is True


@pytest.mark.parametrize("code, data, check", UPCA_EXAMPLES)
def test_upca_check_digit_matches_published_examples(code, data, check):
    assert compute_upca_check_digit(data) == check
    assert complete_upca(data) == code


@pytest.mark.parametrize("code, data, check", UPCA_EXAMPLES)
def test_valid_upca_codes_validate(code, data, check):
    assert validate_upca(code) is True


def test_ean13_wrong_check_digit_is_invalid_not_error():
    assert validate_ean13("4006381333932") is False
    assert validate_ean13("9780306406150") is False


def test_upca_wrong_check_digit_is_invalid_not_error():
    assert validate_upca("036000291453") is False
    assert validate_upca("012345678900") is False


def test_check_digit_wraps_modulo_ten():
    # All zeros: weighted sum 0, so (10 - 0) % 10 == 0 rather than 10.
    assert compute_ean13_check_digit("000000000000") == 0
    # Twelve nines: weighted sum 9 * (6*1 + 6*3) = 216, so (10 - 6) % 10 == 4.
    assert compute_ean13_check_digit("999999999999") == 4
    # Eleven nines as UPC-A: EAN form "0" + nines has weighted sum 207, so check 3.
    assert compute_upca_check_digit("99999999999") == 3


def test_exactly_one_check_digit_validates_for_each_body():
    body = "123456789012"
    valid = [d for d in "0123456789" if validate_ean13(body + d)]
    assert valid == [str(compute_ean13_check_digit(body))]

    body_upc = "12345678901"
    valid_upc = [d for d in "0123456789" if validate_upca(body_upc + d)]
    assert valid_upc == [str(compute_upca_check_digit(body_upc))]


def test_upca_is_ean13_with_leading_zero():
    for body in ["03600029145", "01234567890", "12345678901", "99999999999"]:
        assert compute_upca_check_digit(body) == compute_ean13_check_digit("0" + body)
        upca = complete_upca(body)
        assert validate_upca(upca) is validate_ean13("0" + upca)


def test_round_trip_for_many_deterministic_bodies():
    for i in range(500):
        ean_body = f"{i * 1_234_567_891 % 10**12:012d}"
        ean = complete_ean13(ean_body)
        assert len(ean) == 13
        assert validate_ean13(ean) is True
        bad = ean[:-1] + str((int(ean[-1]) + 1) % 10)
        assert validate_ean13(bad) is False

        upc_body = ean_body[:11]
        upc = complete_upca(upc_body)
        assert len(upc) == 12
        assert validate_upca(upc) is True


def test_results_are_deterministic_across_calls():
    results = {compute_ean13_check_digit("400638133393") for _ in range(5)}
    assert results == {1}


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "4",
        "400638133393",  # 12 digits: too short for a full EAN-13
        "40063813339311",  # 14 digits: too long
        "4006381333931 ",  # trailing space
        " 4006381333931",  # leading space
        "4006-381333931",  # hyphen
        "40063813339X1",  # letter
        "4006381333931\n",  # newline
        "\u0664400638133393",  # Arabic-Indic digit four, then 12 ASCII digits
        "\uff14400638133393",  # full-width digit four, then 12 ASCII digits
        "\u00b2" * 13,  # superscript two: str.isdigit() is True, but not ASCII
    ],
)
def test_validate_ean13_rejects_malformed_input(bad):
    with pytest.raises(InvalidBarcodeError):
        validate_ean13(bad)


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "03600029145",  # 11 digits: too short for UPC-A
        "0360002914522",  # 13 digits: too long
        "03600029145 2",  # space
        "03600-29145 2",  # hyphen
        "03600029145A",  # letter
        "\uff10" * 12,  # full-width zeros
    ],
)
def test_validate_upca_rejects_malformed_input(bad):
    with pytest.raises(InvalidBarcodeError):
        validate_upca(bad)


@pytest.mark.parametrize("bad", ["", "4006381333", "400638133393X", "1" * 13])
def test_compute_ean13_check_digit_rejects_bad_length_or_chars(bad):
    with pytest.raises(InvalidBarcodeError):
        compute_ean13_check_digit(bad)


@pytest.mark.parametrize("bad", ["", "0360002914", "0360002914X", "036000291452"])
def test_compute_upca_check_digit_rejects_bad_length_or_chars(bad):
    with pytest.raises(InvalidBarcodeError):
        compute_upca_check_digit(bad)


@pytest.mark.parametrize("bad", ["", "4006381333"])
def test_complete_ean13_rejects_bad_input(bad):
    with pytest.raises(InvalidBarcodeError):
        complete_ean13(bad)


@pytest.mark.parametrize("bad", ["", "0360002914"])
def test_complete_upca_rejects_bad_input(bad):
    with pytest.raises(InvalidBarcodeError):
        complete_upca(bad)


@pytest.mark.parametrize("bad", [None, 4006381333931, 400638133393, b"4006381333931"])
def test_non_string_input_raises_type_error(bad):
    with pytest.raises(TypeError):
        validate_ean13(bad)
    with pytest.raises(TypeError):
        validate_upca(bad)
    with pytest.raises(TypeError):
        compute_ean13_check_digit(bad)
    with pytest.raises(TypeError):
        compute_upca_check_digit(bad)
    with pytest.raises(TypeError):
        complete_ean13(bad)
    with pytest.raises(TypeError):
        complete_upca(bad)


def test_invalid_barcode_error_is_a_value_error():
    assert issubclass(InvalidBarcodeError, ValueError)
    with pytest.raises(ValueError):
        validate_ean13("short")
