import pytest

from repo_ready.roman_numeral_strict_codec_n23p1 import (
    MAX_VALUE,
    MIN_VALUE,
    from_roman,
    is_canonical_roman,
    to_roman,
)

KNOWN_PAIRS = [
    (1, "I"),
    (2, "II"),
    (3, "III"),
    (4, "IV"),
    (5, "V"),
    (6, "VI"),
    (9, "IX"),
    (10, "X"),
    (14, "XIV"),
    (19, "XIX"),
    (40, "XL"),
    (44, "XLIV"),
    (49, "XLIX"),
    (50, "L"),
    (90, "XC"),
    (99, "XCIX"),
    (100, "C"),
    (400, "CD"),
    (444, "CDXLIV"),
    (500, "D"),
    (900, "CM"),
    (999, "CMXCIX"),
    (1000, "M"),
    (1994, "MCMXCIV"),
    (2024, "MMXXIV"),
    (3888, "MMMDCCCLXXXVIII"),
    (3999, "MMMCMXCIX"),
]


@pytest.mark.parametrize(("value", "numeral"), KNOWN_PAIRS)
def test_to_roman_known_values(value: int, numeral: str) -> None:
    assert to_roman(value) == numeral


@pytest.mark.parametrize(("value", "numeral"), KNOWN_PAIRS)
def test_from_roman_known_values(value: int, numeral: str) -> None:
    assert from_roman(numeral) == value


def test_range_bounds() -> None:
    assert (MIN_VALUE, MAX_VALUE) == (1, 3999)


def test_round_trip_full_range() -> None:
    for value in range(MIN_VALUE, MAX_VALUE + 1):
        numeral = to_roman(value)
        assert from_roman(numeral) == value
        assert is_canonical_roman(numeral)


def test_encoding_is_unique_across_range() -> None:
    numerals = {to_roman(value) for value in range(MIN_VALUE, MAX_VALUE + 1)}
    assert len(numerals) == MAX_VALUE


def test_to_roman_is_deterministic() -> None:
    assert [to_roman(1987) for _ in range(5)] == ["MCMLXXXVII"] * 5


@pytest.mark.parametrize("value", [0, -1, 4000, 10_000])
def test_to_roman_rejects_out_of_range(value: int) -> None:
    with pytest.raises(ValueError, match="between 1 and 3999"):
        to_roman(value)


@pytest.mark.parametrize("value", [True, False, 1.0, "1", None, [1]])
def test_to_roman_rejects_non_integers(value: object) -> None:
    with pytest.raises(TypeError, match="must be an int"):
        to_roman(value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "numeral",
    [
        "IL",  # 49 is XLIX
        "IC",  # 99 is XCIX
        "ID",
        "IM",
        "XD",
        "XM",
        "VX",  # V is never subtracted
        "VL",
        "LC",
        "DM",
        "IIV",  # double subtraction
        "IIX",
        "XXC",
        "CCM",
        "IXIX",
        "IVI",  # IV followed by I is V
        "IXI",
        "XCX",
        "CMC",
        "CDC",
        "IXV",
        "XLX",
    ],
)
def test_from_roman_rejects_malformed_subtractive(numeral: str) -> None:
    with pytest.raises(ValueError, match="not a canonical"):
        from_roman(numeral)
    assert not is_canonical_roman(numeral)


@pytest.mark.parametrize(
    "numeral",
    ["IIII", "VV", "XXXX", "LL", "CCCC", "DD", "MMMM", "VIIII", "IIIII"],
)
def test_from_roman_rejects_excess_repetition(numeral: str) -> None:
    with pytest.raises(ValueError, match="not a canonical"):
        from_roman(numeral)


@pytest.mark.parametrize("numeral", ["IXM", "VM", "XIM", "LXM", "IVX"])
def test_from_roman_rejects_out_of_order(numeral: str) -> None:
    with pytest.raises(ValueError, match="not a canonical"):
        from_roman(numeral)


@pytest.mark.parametrize(
    ("numeral", "bad"),
    [
        ("iv", "iv"),
        ("Xiv", "iv"),
        ("X V", " "),
        (" X", " "),
        ("X\n", "\n"),
        ("XA", "A"),
        ("MMXXIV!", "!"),
        ("12", "12"),
    ],
)
def test_from_roman_rejects_invalid_characters(numeral: str, bad: str) -> None:
    with pytest.raises(ValueError, match="invalid Roman numeral characters") as info:
        from_roman(numeral)
    assert repr(bad) in str(info.value)


def test_from_roman_rejects_empty_string() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        from_roman("")


@pytest.mark.parametrize("value", [None, 4, b"IV", ["I", "V"]])
def test_from_roman_rejects_non_strings(value: object) -> None:
    with pytest.raises(TypeError, match="must be a str"):
        from_roman(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", ["", "iv", "IIII", "IL", None, 4, b"IV"])
def test_is_canonical_roman_false_cases(value: object) -> None:
    assert is_canonical_roman(value) is False


@pytest.mark.parametrize("numeral", ["I", "IV", "MCMXCIV", "MMMCMXCIX"])
def test_is_canonical_roman_true_cases(numeral: str) -> None:
    assert is_canonical_roman(numeral) is True
