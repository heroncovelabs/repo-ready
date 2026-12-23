"""Tests for repo_ready.duration_human_formatter_m23p1."""

from __future__ import annotations

import pytest

from repo_ready.duration_human_formatter_m23p1 import format_duration, parse_duration

CASES = [
    (0, "0s"),
    (1, "1s"),
    (59, "59s"),
    (60, "1m"),
    (61, "1m 1s"),
    (3_599, "59m 59s"),
    (3_600, "1h"),
    (3_601, "1h 1s"),
    (3_660, "1h 1m"),
    (86_399, "23h 59m 59s"),
    (86_400, "1d"),
    (86_401, "1d 1s"),
    (93_784, "1d 2h 3m 4s"),
    (34_560_000, "400d"),
]


@pytest.mark.parametrize(("seconds", "text"), CASES)
def test_format(seconds: int, text: str) -> None:
    assert format_duration(seconds) == text


@pytest.mark.parametrize(("seconds", "text"), CASES)
def test_parse(seconds: int, text: str) -> None:
    assert parse_duration(text) == seconds


def test_round_trip_across_unit_boundaries() -> None:
    for seconds in [*range(0, 7_300), *range(86_000, 90_100), 10**30 + 7]:
        assert parse_duration(format_duration(seconds)) == seconds


@pytest.mark.parametrize("value", [1.0, "1", None, True, False])
def test_format_rejects_non_integers(value: object) -> None:
    with pytest.raises(TypeError):
        format_duration(value)  # type: ignore[arg-type]


def test_format_rejects_negative() -> None:
    with pytest.raises(ValueError):
        format_duration(-1)


@pytest.mark.parametrize("value", [1, None, b"1s"])
def test_parse_rejects_non_strings(value: object) -> None:
    with pytest.raises(TypeError):
        parse_duration(value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "1",
        "s",
        "1w",
        "1S",
        "-1s",
        "+1s",
        "1.5h",
        "1h2m",
        "1h  2m",
        " 1s",
        "1s ",
        "1s\n",
        "1h\t2m",
        "\u0661s",
        "2m 1h",
        "1m 1m",
        "0m",
        "0s 0s",
        "1m 0s",
        "01s",
        "60s",
        "60m",
        "24h",
    ],
)
def test_parse_rejects_invalid_strings(text: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(text)
