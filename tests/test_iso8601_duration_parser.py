import pytest

from repo_ready.iso8601_duration_parser import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    SECONDS_PER_MINUTE,
    Iso8601DurationError,
    parse_iso8601_duration,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("P1D", 86400),
        ("PT1H", 3600),
        ("PT1M", 60),
        ("PT1S", 1),
        ("P1DT2H3M4S", 86400 + 2 * 3600 + 3 * 60 + 4),
        ("P2DT30M", 2 * 86400 + 30 * 60),
        ("PT1H30S", 3600 + 30),
        ("PT2H45M", 2 * 3600 + 45 * 60),
        ("P0D", 0),
        ("PT0S", 0),
        ("P0DT0H0M0S", 0),
    ],
)
def test_parses_valid_durations(text, expected):
    assert parse_iso8601_duration(text) == expected


def test_constants_are_exact():
    assert SECONDS_PER_MINUTE == 60
    assert SECONDS_PER_HOUR == 3600
    assert SECONDS_PER_DAY == 86400


def test_components_may_exceed_their_carry_over_point():
    assert parse_iso8601_duration("PT90M") == 5400
    assert parse_iso8601_duration("PT25H") == 90000
    assert parse_iso8601_duration("PT86400S") == parse_iso8601_duration("P1D")


def test_leading_zeros_are_accepted():
    assert parse_iso8601_duration("P007DT01H") == 7 * 86400 + 3600


def test_large_values_stay_exact_integers():
    result = parse_iso8601_duration("P100000000000000000000D")
    assert isinstance(result, int)
    assert result == 100000000000000000000 * 86400


def test_result_is_int_and_deterministic():
    results = {parse_iso8601_duration("P3DT4H5M6S") for _ in range(5)}
    assert results == {3 * 86400 + 4 * 3600 + 5 * 60 + 6}
    assert type(next(iter(results))) is int


def test_error_is_a_value_error():
    assert issubclass(Iso8601DurationError, ValueError)


@pytest.mark.parametrize("text", ["-P1D", "+P1D", "P-1D", "PT-5S", "-PT1H", "P1DT-1H"])
def test_rejects_signed_or_negative_durations(text):
    with pytest.raises(Iso8601DurationError, match="negative or signed"):
        parse_iso8601_duration(text)


@pytest.mark.parametrize(
    ("text", "component"),
    [
        ("P1Y", "years"),
        ("P2M", "months"),
        ("P3W", "weeks"),
        ("P1Y2M3DT4H", "years"),
        ("P1M1D", "months"),
    ],
)
def test_rejects_ambiguous_calendar_components(text, component):
    with pytest.raises(Iso8601DurationError, match=f"ambiguous calendar component \\({component}\\)"):
        parse_iso8601_duration(text)


@pytest.mark.parametrize("text", ["PT1.5S", "PT0,5H", "P1.0D", "PT.5M"])
def test_rejects_fractional_components(text):
    with pytest.raises(Iso8601DurationError, match="fractional"):
        parse_iso8601_duration(text)


@pytest.mark.parametrize("text", ["P", ""])
def test_rejects_empty_durations(text):
    with pytest.raises(Iso8601DurationError):
        parse_iso8601_duration(text)


def test_rejects_bare_designator_with_specific_message():
    with pytest.raises(Iso8601DurationError, match="no components"):
        parse_iso8601_duration("P")


@pytest.mark.parametrize("text", ["PT", "P1DT"])
def test_rejects_time_designator_without_components(text):
    with pytest.raises(Iso8601DurationError, match="'T' has no components"):
        parse_iso8601_duration(text)


@pytest.mark.parametrize(
    "text",
    [
        "1D",  # missing P
        "p1d",  # lowercase designators
        "P1d",
        "pT1H",
        "P1H",  # time component without T
        "P1S",
        "PT1D",  # date component after T
        "PT1S1M",  # out of order
        "PT1M1H",
        "PT1H1H",  # repeated
        "P1D1D",
        "PTT1H",
        "PD",  # designator without a number
        "PTH",
        "P 1D",  # whitespace
        " P1D",
        "P1D ",
        "P1D\n",
        "P1DT1H\n",
        "P١D",  # non-ASCII digit
        "P1X",
        "P1E3D",
        "P1D2",
    ],
)
def test_rejects_malformed_durations(text):
    with pytest.raises(Iso8601DurationError, match="invalid ISO-8601 duration"):
        parse_iso8601_duration(text)


@pytest.mark.parametrize("value", [None, 3600, 1.5, b"PT1S", ["PT1S"]])
def test_rejects_non_string_input(value):
    with pytest.raises(TypeError, match="duration must be a str"):
        parse_iso8601_duration(value)
