import pytest

from repo_ready.isbn13_checksum_validator_a23p1 import (
    InvalidISBNError,
    compact_isbn,
    is_valid_isbn,
    is_valid_isbn10,
    is_valid_isbn13,
    isbn10_check_digit,
    isbn10_to_isbn13,
    isbn13_check_digit,
    normalize_isbn,
    to_isbn13,
    validate_isbn10,
    validate_isbn13,
)


# --- compact_isbn -----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0-306-40615-2", "0306406152"),
        ("  978 0 306 40615 7  ", "9780306406157"),
        ("0-8044-2957-x", "080442957X"),
        ("0306406152", "0306406152"),
    ],
)
def test_compact_isbn_strips_separators_and_uppercases(raw: str, expected: str) -> None:
    assert compact_isbn(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "- - -"])
def test_compact_isbn_rejects_empty(raw: str) -> None:
    with pytest.raises(InvalidISBNError, match="empty"):
        compact_isbn(raw)


# --- check digits -----------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("030640615", "2"),
        ("080442957", "X"),
        ("000000000", "0"),
        ("999999999", "9"),
        ("123456789", "X"),
    ],
)
def test_isbn10_check_digit(body: str, expected: str) -> None:
    assert isbn10_check_digit(body) == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("978030640615", "7"),
        ("978080442957", "3"),
        ("979109063607", "1"),
        ("978000000000", "2"),
        ("000000000000", "0"),
    ],
)
def test_isbn13_check_digit(body: str, expected: str) -> None:
    assert isbn13_check_digit(body) == expected


@pytest.mark.parametrize("body", ["", "03064061", "0306406152", "03064061X", "03064O615", "０３０６４０６１５"])
def test_isbn10_check_digit_rejects_bad_body(body: str) -> None:
    with pytest.raises(InvalidISBNError, match="9 ASCII digits"):
        isbn10_check_digit(body)


@pytest.mark.parametrize("body", ["", "97803064061", "9780306406157", "97803064061X", "978-03064061"])
def test_isbn13_check_digit_rejects_bad_body(body: str) -> None:
    with pytest.raises(InvalidISBNError, match="12 ASCII digits"):
        isbn13_check_digit(body)


@pytest.mark.parametrize("func", [isbn10_check_digit, isbn13_check_digit])
@pytest.mark.parametrize("value", [None, 306406152, b"030640615", ["0"]])
def test_check_digit_rejects_non_str(func, value) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(TypeError, match="must be a str"):
        func(value)


# --- validate_isbn10 / validate_isbn13 --------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0-306-40615-2", "0306406152"),
        ("0 8044 2957 X", "080442957X"),
        ("080442957x", "080442957X"),
        ("0000000000", "0000000000"),
    ],
)
def test_validate_isbn10_accepts_valid(raw: str, expected: str) -> None:
    assert validate_isbn10(raw) == expected


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("030640615", "10 characters"),
        ("03064061522", "10 characters"),
        ("0306406153", "check digit mismatch: expected 2, got 3"),
        ("080442957 0", "check digit mismatch: expected X, got 0"),
        ("X306406152", "9 ASCII digits"),
        ("03064061A2", "9 ASCII digits"),
        ("030640615Y", "digit or X"),
    ],
)
def test_validate_isbn10_rejects_invalid(raw: str, message: str) -> None:
    with pytest.raises(InvalidISBNError, match=message):
        validate_isbn10(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("978-0-306-40615-7", "9780306406157"),
        ("978 0 8044 2957 3", "9780804429573"),
        ("979-10-90636-07-1", "9791090636071"),
    ],
)
def test_validate_isbn13_accepts_valid(raw: str, expected: str) -> None:
    assert validate_isbn13(raw) == expected


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("978030640615", "13 ASCII digits"),
        ("97803064061577", "13 ASCII digits"),
        ("978030640615X", "13 ASCII digits"),
        ("9780306406158", "check digit mismatch: expected 7, got 8"),
        ("0000000000000", "978 or 979"),
        ("9770306406157", "978 or 979"),
    ],
)
def test_validate_isbn13_rejects_invalid(raw: str, message: str) -> None:
    with pytest.raises(InvalidISBNError, match=message):
        validate_isbn13(raw)


@pytest.mark.parametrize("func", [compact_isbn, validate_isbn10, validate_isbn13, normalize_isbn, isbn10_to_isbn13, to_isbn13])
@pytest.mark.parametrize("value", [None, 9780306406157, b"0306406152"])
def test_string_api_rejects_non_str(func, value) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(TypeError, match="must be a str"):
        func(value)


def test_invalid_isbn_error_is_value_error() -> None:
    assert issubclass(InvalidISBNError, ValueError)


# --- boolean predicates -----------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "v10", "v13", "either"),
    [
        ("0-306-40615-2", True, False, True),
        ("080442957X", True, False, True),
        ("978-0-306-40615-7", False, True, True),
        ("9791090636071", False, True, True),
        ("0306406153", False, False, False),
        ("9780306406158", False, False, False),
        ("", False, False, False),
        ("not an isbn", False, False, False),
        (None, False, False, False),
        (306406152, False, False, False),
    ],
)
def test_predicates(raw: object, v10: bool, v13: bool, either: bool) -> None:
    assert is_valid_isbn10(raw) is v10
    assert is_valid_isbn13(raw) is v13
    assert is_valid_isbn(raw) is either


# --- normalize_isbn ---------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0-306-40615-2", "0306406152"),
        ("0-8044-2957-x", "080442957X"),
        ("978-0-306-40615-7", "9780306406157"),
    ],
)
def test_normalize_isbn_keeps_format(raw: str, expected: str) -> None:
    assert normalize_isbn(raw) == expected


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("12345", "10 or 13 characters"),
        ("123456789012", "10 or 13 characters"),
        ("", "empty"),
        ("0306406153", "check digit mismatch"),
        ("9780306406158", "check digit mismatch"),
    ],
)
def test_normalize_isbn_rejects_invalid(raw: str, message: str) -> None:
    with pytest.raises(InvalidISBNError, match=message):
        normalize_isbn(raw)


# --- conversion -------------------------------------------------------------


@pytest.mark.parametrize(
    ("isbn10", "isbn13"),
    [
        ("0-306-40615-2", "9780306406157"),
        ("080442957X", "9780804429573"),
        ("0000000000", "9780000000002"),
    ],
)
def test_isbn10_to_isbn13(isbn10: str, isbn13: str) -> None:
    result = isbn10_to_isbn13(isbn10)
    assert result == isbn13
    assert is_valid_isbn13(result)


@pytest.mark.parametrize("raw", ["0306406153", "9780306406157", "abc"])
def test_isbn10_to_isbn13_rejects_invalid(raw: str) -> None:
    with pytest.raises(InvalidISBNError):
        isbn10_to_isbn13(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0-306-40615-2", "9780306406157"),
        ("978-0-306-40615-7", "9780306406157"),
        ("979-10-90636-07-1", "9791090636071"),
    ],
)
def test_to_isbn13(raw: str, expected: str) -> None:
    assert to_isbn13(raw) == expected


def test_to_isbn13_rejects_invalid() -> None:
    with pytest.raises(InvalidISBNError, match="check digit mismatch"):
        to_isbn13("0306406153")


def test_conversion_is_deterministic() -> None:
    results = {to_isbn13("0-8044-2957-X") for _ in range(5)}
    assert results == {"9780804429573"}
