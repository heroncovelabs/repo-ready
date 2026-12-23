import pytest

from repo_ready.roman_numeral_strict_codec_a23p1 import (
    MAX_VALUE,
    MIN_VALUE,
    RomanNumeralError,
    int_to_roman,
    roman_to_int,
)

KNOWN_PAIRS = [
    (1, "I"),
    (2, "II"),
    (3, "III"),
    (4, "IV"),
    (5, "V"),
    (9, "IX"),
    (14, "XIV"),
    (40, "XL"),
    (44, "XLIV"),
    (49, "XLIX"),
    (90, "XC"),
    (99, "XCIX"),
    (400, "CD"),
    (444, "CDXLIV"),
    (500, "D"),
    (900, "CM"),
    (1994, "MCMXCIV"),
    (2024, "MMXXIV"),
    (3888, "MMMDCCCLXXXVIII"),
    (3999, "MMMCMXCIX"),
]


@pytest.mark.parametrize(("value", "numeral"), KNOWN_PAIRS)
def test_int_to_roman_known_values(value: int, numeral: str) -> None:
    assert int_to_roman(value) == numeral


@pytest.mark.parametrize(("value", "numeral"), KNOWN_PAIRS)
def test_roman_to_int_known_values(value: int, numeral: str) -> None:
    assert roman_to_int(numeral) == value


def test_round_trip_full_range() -> None:
    seen: set[str] = set()
    for value in range(MIN_VALUE, MAX_VALUE + 1):
        numeral = int_to_roman(value)
        assert roman_to_int(numeral) == value
        seen.add(numeral)
    assert len(seen) == MAX_VALUE


def test_encoding_is_deterministic() -> None:
    assert [int_to_roman(1994) for _ in range(3)] == ["MCMXCIV"] * 3


def test_bounds_constants() -> None:
    assert (MIN_VALUE, MAX_VALUE) == (1, 3999)


@pytest.mark.parametrize("value", [0, -1, 4000, 10**6])
def test_int_to_roman_rejects_out_of_range(value: int) -> None:
    with pytest.raises(RomanNumeralError, match="between 1 and 3999"):
        int_to_roman(value)


@pytest.mark.parametrize("value", [True, False, 1.0, "1", None])
def test_int_to_roman_rejects_non_int(value: object) -> None:
    with pytest.raises(TypeError):
        int_to_roman(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [None, 1, b"IV", ["I"]])
def test_roman_to_int_rejects_non_str(value: object) -> None:
    with pytest.raises(TypeError):
        roman_to_int(value)  # type: ignore[arg-type]


def test_roman_to_int_rejects_empty() -> None:
    with pytest.raises(RomanNumeralError, match="empty"):
        roman_to_int("")


@pytest.mark.parametrize("numeral", ["iv", "Iv", " IV", "IV ", "I V", "IVZ", "4", "Ⅳ"])
def test_roman_to_int_rejects_invalid_characters(numeral: str) -> None:
    with pytest.raises(RomanNumeralError, match="invalid characters"):
        roman_to_int(numeral)


@pytest.mark.parametrize(
    "numeral",
    [
        # Malformed subtractive pairs.
        "IL",
        "IC",
        "ID",
        "IM",
        "XD",
        "XM",
        "VX",
        "LC",
        "DM",
        # Stacked or chained subtractions.
        "IIX",
        "IIV",
        "XXC",
        "CCM",
        "IXC",
        "IVX",
        # Subtractive followed by a symbol it overlaps.
        "IXI",
        "IVI",
        "XCX",
        "CMC",
        "IXV",
        "XLX",
        # Too many repeats.
        "IIII",
        "XXXX",
        "CCCC",
        "MMMM",
        "VV",
        "LL",
        "DD",
        # Non-canonical additive forms.
        "VIV",
        "LXL",
        "DCD",
        "VIIII",
        "XIIII",
    ],
)
def test_roman_to_int_rejects_non_canonical(numeral: str) -> None:
    with pytest.raises(RomanNumeralError, match="canonical"):
        roman_to_int(numeral)


def test_errors_are_value_errors() -> None:
    assert issubclass(RomanNumeralError, ValueError)
    with pytest.raises(ValueError):
        roman_to_int("IIII")
