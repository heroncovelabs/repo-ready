import pytest

from repo_ready.rfc3339_timestamp_normalizer import (
    Rfc3339TimestampError,
    normalize_rfc3339_timestamp,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2024-03-15T12:34:56Z", "2024-03-15T12:34:56Z"),
        ("2024-03-15T12:34:56+00:00", "2024-03-15T12:34:56Z"),
        ("2024-03-15T12:34:56-00:00", "2024-03-15T12:34:56Z"),
        ("2024-03-15T12:34:56+02:00", "2024-03-15T10:34:56Z"),
        ("2024-03-15T12:34:56-07:00", "2024-03-15T19:34:56Z"),
        ("2024-03-15T12:34:56+05:30", "2024-03-15T07:04:56Z"),
        ("2024-03-15T12:34:56+05:45", "2024-03-15T06:49:56Z"),
        ("2024-03-15T12:34:56-09:30", "2024-03-15T22:04:56Z"),
        ("2024-03-15T12:34:56+23:59", "2024-03-14T12:35:56Z"),
        ("2024-03-15T12:34:56-23:59", "2024-03-16T12:33:56Z"),
    ],
)
def test_offsets_are_converted_to_utc(raw, expected):
    assert normalize_rfc3339_timestamp(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2024-01-01T00:30:00+01:00", "2023-12-31T23:30:00Z"),
        ("2023-12-31T23:30:00-01:00", "2024-01-01T00:30:00Z"),
        ("2024-03-01T00:00:00+00:01", "2024-02-29T23:59:00Z"),
        ("2023-03-01T00:00:00+00:01", "2023-02-28T23:59:00Z"),
        ("2024-02-28T23:00:00-02:00", "2024-02-29T01:00:00Z"),
        ("2024-02-29T12:00:00Z", "2024-02-29T12:00:00Z"),
        ("2000-02-29T00:00:00Z", "2000-02-29T00:00:00Z"),
    ],
)
def test_conversion_crosses_day_month_and_year_boundaries(raw, expected):
    assert normalize_rfc3339_timestamp(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2024-03-15T12:34:56.5Z", "2024-03-15T12:34:56.5Z"),
        ("2024-03-15T12:34:56.500Z", "2024-03-15T12:34:56.5Z"),
        ("2024-03-15T12:34:56.000Z", "2024-03-15T12:34:56Z"),
        ("2024-03-15T12:34:56.0Z", "2024-03-15T12:34:56Z"),
        ("2024-03-15T12:34:56.000001Z", "2024-03-15T12:34:56.000001Z"),
        ("2024-03-15T12:34:56.123456789+01:00", "2024-03-15T11:34:56.123456789Z"),
        ("2024-03-15T12:34:56.1234567890120-03:00", "2024-03-15T15:34:56.123456789012Z"),
    ],
)
def test_fraction_keeps_significant_digits_and_drops_trailing_zeros(raw, expected):
    assert normalize_rfc3339_timestamp(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "2024-03-15t12:34:56z",
        "2024-03-15 12:34:56Z",
        "2024-03-15T12:34:56z",
        "2024-03-15t12:34:56Z",
    ],
)
def test_lowercase_designators_and_space_separator_are_accepted(raw):
    assert normalize_rfc3339_timestamp(raw) == "2024-03-15T12:34:56Z"


def test_extreme_representable_values():
    assert normalize_rfc3339_timestamp("0001-01-01T00:00:00Z") == "0001-01-01T00:00:00Z"
    assert normalize_rfc3339_timestamp("0001-01-01T01:00:00+01:00") == "0001-01-01T00:00:00Z"
    assert normalize_rfc3339_timestamp("9999-12-31T23:59:59.999999999Z") == (
        "9999-12-31T23:59:59.999999999Z"
    )
    assert normalize_rfc3339_timestamp("9999-12-31T22:59:59-01:00") == "9999-12-31T23:59:59Z"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2016-12-31T23:59:60Z", "2016-12-31T23:59:60Z"),
        ("2016-12-31T15:59:60-08:00", "2016-12-31T23:59:60Z"),
        ("2017-01-01T00:59:60.25+01:00", "2016-12-31T23:59:60.25Z"),
        ("2015-06-30T23:59:60Z", "2015-06-30T23:59:60Z"),
    ],
)
def test_leap_second_at_utc_month_end_is_preserved(raw, expected):
    assert normalize_rfc3339_timestamp(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "2016-12-31T23:59:60+01:00",
        "2016-12-30T23:59:60Z",
        "2016-12-31T23:58:60Z",
        "2016-12-31T22:59:60Z",
    ],
)
def test_leap_second_outside_utc_month_end_is_rejected(raw):
    with pytest.raises(Rfc3339TimestampError, match="leap second"):
        normalize_rfc3339_timestamp(raw)


def test_output_is_idempotent_and_deterministic():
    raw = "2024-07-04T09:15:30.250-04:00"
    first = normalize_rfc3339_timestamp(raw)
    assert first == "2024-07-04T13:15:30.25Z"
    assert normalize_rfc3339_timestamp(first) == first
    assert [normalize_rfc3339_timestamp(raw) for _ in range(3)] == [first] * 3


def test_same_instant_with_different_offsets_normalizes_identically():
    variants = [
        "2024-05-01T12:00:00Z",
        "2024-05-01T14:00:00+02:00",
        "2024-05-01T07:00:00-05:00",
        "2024-05-02T01:45:00+13:45",
    ]
    assert {normalize_rfc3339_timestamp(v) for v in variants} == {"2024-05-01T12:00:00Z"}


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "2024-03-15",
        "12:34:56Z",
        "2024-03-15T12:34:56",
        "2024-03-15T12:34Z",
        "2024-03-15T12:34:56.Z",
        "2024-03-15T12:34:56,5Z",
        "2024-3-15T12:34:56Z",
        "24-03-15T12:34:56Z",
        "20240315T123456Z",
        "2024-03-15_12:34:56Z",
        "2024-03-15  12:34:56Z",
        "2024-03-15T12:34:56+0200",
        "2024-03-15T12:34:56+02",
        "2024-03-15T12:34:56+2:00",
        "2024-03-15T12:34:56 +02:00",
        "2024-03-15T12:34:56UTC",
        "2024-03-15T12:34:56ZZ",
        " 2024-03-15T12:34:56Z",
        "2024-03-15T12:34:56Z ",
        "2024-03-15T12:34:56Z\n",
        "+2024-03-15T12:34:56Z",
        "2024-03-15T12:34:56Ｚ",
        "٢024-03-15T12:34:56Z",
    ],
)
def test_malformed_strings_are_rejected(raw):
    with pytest.raises(Rfc3339TimestampError, match="not an RFC 3339 timestamp"):
        normalize_rfc3339_timestamp(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "2024-00-15T12:34:56Z",
        "2024-13-15T12:34:56Z",
        "2024-03-00T12:34:56Z",
        "2024-03-32T12:34:56Z",
        "2023-02-29T12:00:00Z",
        "1900-02-29T12:00:00Z",
        "2024-04-31T12:00:00Z",
        "2024-03-15T24:00:00Z",
        "2024-03-15T12:60:00Z",
        "0000-01-01T00:00:00Z",
    ],
)
def test_impossible_dates_and_times_are_rejected(raw):
    with pytest.raises(Rfc3339TimestampError, match="invalid date or time"):
        normalize_rfc3339_timestamp(raw)


def test_second_above_leap_second_is_rejected():
    with pytest.raises(Rfc3339TimestampError, match="second out of range"):
        normalize_rfc3339_timestamp("2024-03-15T12:34:61Z")


@pytest.mark.parametrize(
    "raw",
    [
        "2024-03-15T12:34:56+24:00",
        "2024-03-15T12:34:56-99:00",
        "2024-03-15T12:34:56+05:60",
    ],
)
def test_out_of_range_offsets_are_rejected(raw):
    with pytest.raises(Rfc3339TimestampError, match="offset out of range"):
        normalize_rfc3339_timestamp(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "0001-01-01T00:30:00+01:00",
        "9999-12-31T23:30:00-01:00",
    ],
)
def test_instants_outside_representable_utc_range_are_rejected(raw):
    with pytest.raises(Rfc3339TimestampError, match="representable UTC range"):
        normalize_rfc3339_timestamp(raw)


def test_error_is_a_value_error():
    with pytest.raises(ValueError):
        normalize_rfc3339_timestamp("not a timestamp")


@pytest.mark.parametrize("value", [None, 1710506096, 1.5, b"2024-03-15T12:34:56Z", ["x"]])
def test_non_string_input_raises_type_error(value):
    with pytest.raises(TypeError, match="timestamp must be a str"):
        normalize_rfc3339_timestamp(value)
