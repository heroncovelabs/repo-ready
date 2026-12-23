import pytest

from repo_ready.iso8601_duration_parser_c23p1 import (
    SECONDS_PER_DAY,
    DurationParseError,
    parse_duration,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("P1DT2H3M4S", 93784),
        ("P1D", 86400),
        ("PT1H", 3600),
        ("PT1M", 60),
        ("PT1S", 1),
        ("PT0S", 0),
        ("P0D", 0),
        ("P0DT0H0M0S", 0),
        ("PT1H30M", 5400),
        ("PT1H5S", 3605),
        ("PT2M30S", 150),
        ("P2DT12H", 216000),
        ("P1DT1S", 86401),
        ("PT36H", 129600),
        ("PT90M", 5400),
        ("PT3600S", 3600),
        ("PT007S", 7),
    ],
)
def test_parses_valid_durations(text: str, expected: int) -> None:
    assert parse_duration(text) == expected


def test_result_is_exact_int_for_large_values() -> None:
    days = 10**20
    result = parse_duration(f"P{days}DT1S")
    assert type(result) is int
    assert result == days * SECONDS_PER_DAY + 1


def test_parsing_is_deterministic() -> None:
    results = {parse_duration("P3DT4H5M6S") for _ in range(10)}
    assert results == {3 * 86400 + 4 * 3600 + 5 * 60 + 6}


@pytest.mark.parametrize("text", ["-P1D", "P-1D", "PT-5S", "+P1D", "PT+5S"])
def test_rejects_signed_components(text: str) -> None:
    with pytest.raises(DurationParseError, match="signed or negative"):
        parse_duration(text)


@pytest.mark.parametrize("text", ["PT1.5S", "PT1,5S", "P0.5D", "PT.5H"])
def test_rejects_fractional_components(text: str) -> None:
    with pytest.raises(DurationParseError, match="fractional"):
        parse_duration(text)


@pytest.mark.parametrize("text", ["P1Y", "P2M", "P1W", "P1Y2M3DT4H", "P1MT1M"])
def test_rejects_ambiguous_calendar_units(text: str) -> None:
    with pytest.raises(DurationParseError, match="ambiguous"):
        parse_duration(text)


@pytest.mark.parametrize("text", ["PT", "P1DT"])
def test_rejects_dangling_time_designator(text: str) -> None:
    with pytest.raises(DurationParseError, match="'T' must be followed"):
        parse_duration(text)


def test_rejects_bare_designator() -> None:
    with pytest.raises(DurationParseError, match="no components"):
        parse_duration("P")


def test_rejects_empty_string() -> None:
    with pytest.raises(DurationParseError, match="empty"):
        parse_duration("")


@pytest.mark.parametrize("text", ["1D", "T1H", "p1d", "D1"])
def test_rejects_missing_leading_designator(text: str) -> None:
    with pytest.raises(DurationParseError, match="must start with 'P'"):
        parse_duration(text)


@pytest.mark.parametrize(
    "text",
    [
        "P1H",  # time unit outside the time part
        "PT1D",  # date unit inside the time part
        "PT1S1M",  # out of order
        "PT1M1H",  # out of order
        "PT1H1H",  # repeated
        "P1D1D",  # repeated
        "PTT1H",  # repeated designator
        "P1DT1HT1M",
        "PD",  # missing number
        "PTS",
        "pt1s",  # lowercase
        "PT1s",
        " PT1S",  # whitespace
        "PT1S ",
        "PT1S\n",
        "PT1 S",
        "PT\N{ARABIC-INDIC DIGIT ONE}S",  # non-ASCII digit
        "PT1e3S",
        "PT1",
    ],
)
def test_rejects_malformed_durations(text: str) -> None:
    with pytest.raises(DurationParseError, match="invalid ISO-8601 duration"):
        parse_duration(text)


def test_error_is_value_error() -> None:
    with pytest.raises(ValueError):
        parse_duration("garbage")


@pytest.mark.parametrize("value", [None, 5, 3.0, b"PT1S", ["PT1S"]])
def test_rejects_non_string_input(value: object) -> None:
    with pytest.raises(TypeError, match="must be a str"):
        parse_duration(value)  # type: ignore[arg-type]
