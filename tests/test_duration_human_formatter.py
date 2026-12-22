import pytest

from repo_ready.duration_human_formatter import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    SECONDS_PER_MINUTE,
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
        (3599, "59m 59s"),
        (3600, "1h"),
        (3601, "1h 1s"),
        (3660, "1h 1m"),
        (3661, "1h 1m 1s"),
        (86399, "23h 59m 59s"),
        (86400, "1d"),
        (86401, "1d 1s"),
        (90000, "1d 1h"),
        (93784, "1d 2h 3m 4s"),
        (2 * SECONDS_PER_DAY + 3 * SECONDS_PER_HOUR, "2d 3h"),
        (1_000_000, "11d 13h 46m 40s"),
    ],
)
def test_format_known_values(seconds, expected):
    assert format_duration(seconds) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0s", 0),
        ("1s", 1),
        ("1m", 60),
        ("1m 1s", 61),
        ("1h", 3600),
        ("1h 1m 1s", 3661),
        ("1d", 86400),
        ("1d 2h 3m 4s", 93784),
        ("2d 3h", 183600),
        ("11d 13h 46m 40s", 1_000_000),
        ("100d", 100 * SECONDS_PER_DAY),
    ],
)
def test_parse_known_values(text, expected):
    assert parse_duration(text) == expected


def test_format_zero_is_single_zero_seconds():
    assert format_duration(0) == "0s"


def test_format_omits_zero_components_in_the_middle():
    assert format_duration(SECONDS_PER_DAY + SECONDS_PER_MINUTE) == "1d 1m"
    assert format_duration(SECONDS_PER_DAY + SECONDS_PER_HOUR + 5) == "1d 1h 5s"


def test_format_has_no_upper_bound_on_days():
    assert format_duration(365 * SECONDS_PER_DAY) == "365d"
    assert format_duration(10**12) == "11574074d 1h 46m 40s"
    assert parse_duration(format_duration(10**12)) == 10**12


@pytest.mark.parametrize("seconds", [-1, -60, -10**9])
def test_format_rejects_negative_values(seconds):
    with pytest.raises(ValueError):
        format_duration(seconds)


@pytest.mark.parametrize("value", [1.0, 60.5, "60", None, [1], 1j])
def test_format_rejects_non_int_values(value):
    with pytest.raises(TypeError):
        format_duration(value)


def test_format_rejects_bool():
    with pytest.raises(TypeError):
        format_duration(True)
    with pytest.raises(TypeError):
        format_duration(False)


def test_format_int_subclass_is_rejected():
    class Seconds(int):
        pass

    with pytest.raises(TypeError):
        format_duration(Seconds(5))


def test_format_is_deterministic():
    assert [format_duration(n) for n in (3661, 3661)] == ["1h 1m 1s", "1h 1m 1s"]


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "1",
        "s",
        "1x",
        "1 s",
        "1.5h",
        "-1s",
        "+1s",
        "1h1m",
        "1H",
        "1S",
        "1w",
        "1ms",
        "1h,2m",
        "1_000s",
        "abc",
        "٣s",
    ],
)
def test_parse_rejects_malformed_text(text):
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize(
    "text",
    [
        " 1h",
        "1h ",
        "1h  2m",
        "1h\t2m",
        "1h\n",
        "1h\u00a02m",
    ],
)
def test_parse_rejects_non_canonical_whitespace(text):
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize(
    "text",
    [
        "0d",
        "0h",
        "0m",
        "1h 0m",
        "0d 1s",
        "1h 0s",
        "0s 1s",
        "0s 0s",
    ],
)
def test_parse_rejects_zero_components(text):
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize(
    "text",
    [
        "00s",
        "01s",
        "01h",
        "1h 02m",
        "1d 00h",
        "007m",
    ],
)
def test_parse_rejects_leading_zeros(text):
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize(
    "text",
    [
        "1s 1m",
        "1m 1h",
        "1s 1h",
        "1h 1d",
        "1s 1d 1h",
        "1m 1d",
    ],
)
def test_parse_rejects_out_of_order_components(text):
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize(
    "text",
    [
        "1h 1h",
        "1s 1s",
        "1d 2d",
        "1m 2m 3m",
        "1d 1h 1d",
    ],
)
def test_parse_rejects_duplicate_units(text):
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize("value", [None, 60, 1.0, b"1m", ["1m"], ("1m",)])
def test_parse_rejects_non_str_values(value):
    with pytest.raises(TypeError):
        parse_duration(value)


def test_parse_error_messages_do_not_echo_input():
    secret = "sECRET-token-123"
    with pytest.raises(ValueError) as excinfo:
        parse_duration(secret)
    assert secret not in str(excinfo.value)


def test_format_error_messages_do_not_echo_input():
    with pytest.raises(ValueError) as excinfo:
        format_duration(-987654321)
    assert "987654321" not in str(excinfo.value)


def test_round_trip_from_seconds_is_lossless():
    for seconds in range(0, 5000):
        assert parse_duration(format_duration(seconds)) == seconds


@pytest.mark.parametrize(
    "seconds",
    [
        SECONDS_PER_DAY - 1,
        SECONDS_PER_DAY,
        SECONDS_PER_DAY + 1,
        SECONDS_PER_HOUR - 1,
        SECONDS_PER_HOUR,
        SECONDS_PER_HOUR + 1,
        SECONDS_PER_MINUTE - 1,
        SECONDS_PER_MINUTE,
        SECONDS_PER_MINUTE + 1,
        7 * SECONDS_PER_DAY + 23 * SECONDS_PER_HOUR + 59 * SECONDS_PER_MINUTE + 59,
        2**40,
        2**63,
    ],
)
def test_round_trip_at_unit_boundaries(seconds):
    assert parse_duration(format_duration(seconds)) == seconds


@pytest.mark.parametrize("seconds", range(0, 200_000, 997))
def test_round_trip_is_canonical_both_ways(seconds):
    text = format_duration(seconds)
    assert format_duration(parse_duration(text)) == text


@pytest.mark.parametrize(
    "text",
    [
        "0s",
        "1s",
        "59s",
        "1m",
        "1m 1s",
        "59m 59s",
        "1h",
        "23h 59m 59s",
        "1d",
        "1d 1s",
        "1d 2h 3m 4s",
        "999d 23h 59m 59s",
    ],
)
def test_canonical_strings_round_trip_exactly(text):
    assert format_duration(parse_duration(text)) == text


def test_parse_then_format_normalises_nothing_for_accepted_input():
    # The grammar is one-to-one, so any accepted string is already canonical.
    for text in ("1d 2h", "3m 4s", "5h", "9d 8h 7m 6s"):
        assert format_duration(parse_duration(text)) == text


def test_exported_unit_constants():
    assert SECONDS_PER_MINUTE == 60
    assert SECONDS_PER_HOUR == 3600
    assert SECONDS_PER_DAY == 86400
