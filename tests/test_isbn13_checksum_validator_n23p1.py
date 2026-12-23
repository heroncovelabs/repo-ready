import pytest

from repo_ready.isbn13_checksum_validator_n23p1 import (
    InvalidISBNError,
    compact_isbn,
    is_valid_isbn,
    is_valid_isbn10,
    is_valid_isbn13,
    isbn10_check_digit,
    isbn10_to_isbn13,
    isbn13_check_digit,
    normalize_isbn,
)


class TestCompactIsbn:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("0-306-40615-2", "0306406152"),
            ("0 306 40615 2", "0306406152"),
            ("  080442957x  ", "080442957X"),
            ("978-0-306-40615-7", "9780306406157"),
            ("9780306406158", "9780306406158"),  # checksum is not checked here
        ],
    )
    def test_strips_separators_and_uppercases(self, raw: str, expected: str) -> None:
        assert compact_isbn(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        ["", "   ", "---", "123", "12345678901", "12345678901234", "03064O6152", "X306406152",
         "030640615Y", "978030640615X", "978-0-306-4061a-7", "٣" * 10, "0306406152\n1"],
    )
    def test_rejects_malformed(self, raw: str) -> None:
        with pytest.raises(InvalidISBNError):
            compact_isbn(raw)

    @pytest.mark.parametrize("raw", [None, 306406152, b"0306406152", ["0306406152"]])
    def test_rejects_non_string(self, raw: object) -> None:
        with pytest.raises(TypeError):
            compact_isbn(raw)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        assert issubclass(InvalidISBNError, ValueError)


class TestCheckDigits:
    @pytest.mark.parametrize(
        ("first9", "expected"),
        [("030640615", "2"), ("080442957", "X"), ("071670344", "0"), ("019853453", "1"), ("000000000", "0")],
    )
    def test_isbn10_check_digit(self, first9: str, expected: str) -> None:
        assert isbn10_check_digit(first9) == expected

    @pytest.mark.parametrize(
        ("first12", "expected"),
        [("978030640615", "7"), ("978080442957", "3"), ("979109063607", "1"), ("978000000000", "2"),
         ("000000000000", "0")],
    )
    def test_isbn13_check_digit(self, first12: str, expected: str) -> None:
        assert isbn13_check_digit(first12) == expected

    @pytest.mark.parametrize("bad", ["", "03064061", "0306406152", "03064061X", "0-306-4061", "٣" * 9])
    def test_isbn10_check_digit_rejects_bad_input(self, bad: str) -> None:
        with pytest.raises(InvalidISBNError):
            isbn10_check_digit(bad)

    @pytest.mark.parametrize("bad", ["", "97803064061", "9780306406157", "97803064061X", "978 030640615"])
    def test_isbn13_check_digit_rejects_bad_input(self, bad: str) -> None:
        with pytest.raises(InvalidISBNError):
            isbn13_check_digit(bad)

    def test_check_digit_functions_reject_non_string(self) -> None:
        with pytest.raises(TypeError):
            isbn10_check_digit(30640615)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            isbn13_check_digit(978030640615)  # type: ignore[arg-type]


class TestValidation:
    @pytest.mark.parametrize("raw", ["0-306-40615-2", "080442957X", "080442957x", "0-7167-0344-0", "0 19 853453 1"])
    def test_valid_isbn10(self, raw: str) -> None:
        assert is_valid_isbn10(raw)
        assert is_valid_isbn(raw)
        assert not is_valid_isbn13(raw)

    @pytest.mark.parametrize("raw", ["978-0-306-40615-7", "9780804429573", "979-10-90636-07-1", "978 0 19 853453 2"])
    def test_valid_isbn13(self, raw: str) -> None:
        assert is_valid_isbn13(raw)
        assert is_valid_isbn(raw)
        assert not is_valid_isbn10(raw)

    @pytest.mark.parametrize("raw", ["0306406153", "0804429570", "071670344X", "0306406152 0"])
    def test_invalid_isbn10_checksum(self, raw: str) -> None:
        assert not is_valid_isbn10(raw)
        assert not is_valid_isbn(raw)

    @pytest.mark.parametrize(
        "raw",
        ["9780306406158", "9790000000000", "0000000000000", "9770306406157"],  # last two: bad prefix
    )
    def test_invalid_isbn13(self, raw: str) -> None:
        assert not is_valid_isbn13(raw)
        assert not is_valid_isbn(raw)

    @pytest.mark.parametrize("raw", ["", "abc", "12345", None, 9780306406157])
    def test_validators_return_false_for_garbage(self, raw: object) -> None:
        assert not is_valid_isbn10(raw)  # type: ignore[arg-type]
        assert not is_valid_isbn13(raw)  # type: ignore[arg-type]
        assert not is_valid_isbn(raw)  # type: ignore[arg-type]


class TestConversion:
    @pytest.mark.parametrize(
        ("isbn10", "expected"),
        [("0-306-40615-2", "9780306406157"), ("080442957X", "9780804429573"), ("0-19-853453-1", "9780198534532"),
         ("0-7167-0344-0", "9780716703440")],
    )
    def test_isbn10_to_isbn13(self, isbn10: str, expected: str) -> None:
        result = isbn10_to_isbn13(isbn10)
        assert result == expected
        assert is_valid_isbn13(result)

    @pytest.mark.parametrize("bad", ["0306406153", "9780306406157", "", "abc"])
    def test_isbn10_to_isbn13_rejects_invalid(self, bad: str) -> None:
        with pytest.raises(InvalidISBNError):
            isbn10_to_isbn13(bad)

    def test_isbn10_to_isbn13_rejects_non_string(self) -> None:
        with pytest.raises(TypeError):
            isbn10_to_isbn13(None)  # type: ignore[arg-type]


class TestNormalize:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("0-306-40615-2", "9780306406157"), ("080442957x", "9780804429573"),
         ("978-0-306-40615-7", "9780306406157"), (" 979 10 90636 07 1 ", "9791090636071")],
    )
    def test_normalize(self, raw: str, expected: str) -> None:
        assert normalize_isbn(raw) == expected

    def test_normalize_is_idempotent_and_deterministic(self) -> None:
        once = normalize_isbn("0-306-40615-2")
        assert normalize_isbn(once) == once
        assert [normalize_isbn("0-306-40615-2") for _ in range(3)] == [once] * 3

    @pytest.mark.parametrize("bad", ["0306406153", "9780306406158", "9770306406157", "", "12345", "978-0-306-4061X-7"])
    def test_normalize_rejects_invalid(self, bad: str) -> None:
        with pytest.raises(InvalidISBNError):
            normalize_isbn(bad)

    def test_normalize_rejects_non_string(self) -> None:
        with pytest.raises(TypeError):
            normalize_isbn(9780306406157)  # type: ignore[arg-type]
