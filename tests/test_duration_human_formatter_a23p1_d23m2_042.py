import pytest

from repo_ready.duration_human_formatter_a23p1_d23m2_042 import (
    format_duration,
    parse_duration,
)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "0s"),
        (1, "1s"),
        (59, "59s"),
        (60, "1m"),
        (61, "1m 1s"),
        (3600, "1h"),
        (3661, "1h 1m 1s"),
        (86400, "1d"),
        (93784, "1d 2h 3m 4s"),
        (90000, "1d 1h"),
        (86399, "23h 59m 59s"),
        (864000, "10d"),
    ],
)
def test_format_known_values(seconds: int, expected: str) -> None:
    assert format_duration(seconds) == expected


def test_format_rejects_negative() -> None:
    with pytest.raises(ValueError):
        format_duration(-1)


@pytest.mark.parametrize("value", [1.0, "5", None, True])
def test_format_rejects_non_int(value: object) -> None:
    with pytest.raises(TypeError):
        format_duration(value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0s", 0),
        ("1s", 1),
        ("1m", 60),
        ("1d 2h 3m 4s", 93784),
        ("1d 1h", 90000),
        ("23h 59m 59s", 86399),
        ("10d", 864000),
        ("  1h   1m  ", 3660),
    ],
)
def test_parse_known_values(text: str, expected: int) -> None:
    assert parse_duration(text) == expected


@pytest.mark.parametrize(
    "text",
    ["", "   ", "1x", "h", "1", "1.5h", "-1h", "1h1m", "1H"],
)
def test_parse_rejects_malformed(text: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize(
    "text",
    ["1m 1h", "1h 1h", "1s 1m", "1d 1d"],
)
def test_parse_rejects_out_of_order_or_repeated_units(text: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize("text", ["0h", "0d 1h", "1h 0m", "0m 0s"])
def test_parse_rejects_zero_components(text: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize("text", ["01h", "1h 05m", "00s"])
def test_parse_rejects_leading_zeros(text: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize("text", ["24h", "1h 60m", "1m 60s", "60s"])
def test_parse_rejects_out_of_range_components(text: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(text)


def test_parse_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        parse_duration(60)  # type: ignore[arg-type]


def test_parse_accepts_large_day_count() -> None:
    assert parse_duration("1000d 23h 59m 59s") == 1000 * 86400 + 86399


def test_round_trip_is_lossless_over_range() -> None:
    for seconds in list(range(0, 5000)) + [86399, 86400, 10**7 + 3]:
        text = format_duration(seconds)
        assert parse_duration(text) == seconds
        assert format_duration(parse_duration(text)) == text
