import unittest

from repo_ready.pg_ddl_utc_timestamp_normalizer import (
    MAX_EPOCH_MS,
    MIN_EPOCH_MS,
    TimestampError,
    format_utc_timestamp_ms,
    normalize_utc_timestamp,
    parse_utc_timestamp_ms,
)


class TestParse(unittest.TestCase):
    def test_unix_epoch_is_zero(self) -> None:
        self.assertEqual(parse_utc_timestamp_ms("1970-01-01T00:00:00Z"), 0)

    def test_known_instant(self) -> None:
        self.assertEqual(
            parse_utc_timestamp_ms("2024-02-29T12:34:56.789Z"), 1_709_210_096_789
        )

    def test_pre_epoch_is_negative(self) -> None:
        self.assertEqual(parse_utc_timestamp_ms("1969-12-31T23:59:59.999Z"), -1)

    def test_range_bounds(self) -> None:
        self.assertEqual(parse_utc_timestamp_ms("0001-01-01T00:00:00Z"), MIN_EPOCH_MS)
        self.assertEqual(
            parse_utc_timestamp_ms("9999-12-31T23:59:59.999Z"), MAX_EPOCH_MS
        )

    def test_microsecond_digits_do_not_drift(self) -> None:
        # Float Julian-day arithmetic loses these; integer arithmetic must not.
        for text, expected in [
            ("2000-01-01T00:00:00.001Z", 946_684_800_001),
            ("2000-01-01T00:00:00.0014999Z", 946_684_800_001),
            ("2000-01-01T00:00:00.0015Z", 946_684_800_002),
            ("2262-04-11T23:47:16.854775807Z", 9_223_372_036_855),
        ]:
            with self.subTest(text=text):
                self.assertEqual(parse_utc_timestamp_ms(text), expected)


class TestNormalize(unittest.TestCase):
    def test_accepted_spellings(self) -> None:
        expected = "2023-06-15T08:09:10.500Z"
        for text in [
            "2023-06-15T08:09:10.5Z",
            "2023-06-15t08:09:10.50z",
            "2023-06-15 08:09:10.500+00",
            "2023-06-15T08:09:10,5000+0000",
            "2023-06-15T08:09:10.5-00:00",
            "  2023-06-15T08:09:10.500+00:00\n",
        ]:
            with self.subTest(text=text):
                self.assertEqual(normalize_utc_timestamp(text), expected)

    def test_missing_fraction_pads_to_milliseconds(self) -> None:
        self.assertEqual(
            normalize_utc_timestamp("2023-06-15T08:09:10Z"), "2023-06-15T08:09:10.000Z"
        )

    def test_rounding_carries_across_boundaries(self) -> None:
        cases = {
            "2023-06-15T08:09:59.9995Z": "2023-06-15T08:10:00.000Z",
            "2023-12-31T23:59:59.9999Z": "2024-01-01T00:00:00.000Z",
            "2024-02-28T23:59:59.99951Z": "2024-02-29T00:00:00.000Z",
            "2023-06-15T08:09:10.1234Z": "2023-06-15T08:09:10.123Z",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(normalize_utc_timestamp(text), expected)

    def test_public_repo_and_private_repo_values_agree(self) -> None:
        public_repo = normalize_utc_timestamp("2025-03-01 10:00:00.123456+00")
        private_repo = normalize_utc_timestamp("2025-03-01T10:00:00.123Z")
        self.assertEqual(public_repo, private_repo)

    def test_idempotent(self) -> None:
        canonical = "1999-12-31T23:59:59.999Z"
        self.assertEqual(normalize_utc_timestamp(canonical), canonical)


class TestFormat(unittest.TestCase):
    def test_round_trip(self) -> None:
        for epoch_ms in [MIN_EPOCH_MS, -1, 0, 1, 951_782_400_000, MAX_EPOCH_MS]:
            with self.subTest(epoch_ms=epoch_ms):
                text = format_utc_timestamp_ms(epoch_ms)
                self.assertEqual(parse_utc_timestamp_ms(text), epoch_ms)

    def test_negative_values_floor_correctly(self) -> None:
        self.assertEqual(format_utc_timestamp_ms(-1), "1969-12-31T23:59:59.999Z")
        self.assertEqual(format_utc_timestamp_ms(MIN_EPOCH_MS), "0001-01-01T00:00:00.000Z")

    def test_rejects_out_of_range(self) -> None:
        for epoch_ms in [MIN_EPOCH_MS - 1, MAX_EPOCH_MS + 1]:
            with self.subTest(epoch_ms=epoch_ms):
                with self.assertRaises(TimestampError):
                    format_utc_timestamp_ms(epoch_ms)

    def test_rejects_non_int(self) -> None:
        for value in [1.0, True, "0", None]:
            with self.subTest(value=value):
                with self.assertRaises(TimestampError):
                    format_utc_timestamp_ms(value)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_rejects_malformed_and_out_of_range_values(self) -> None:
        for text in [
            "",
            "2023-06-15",
            "2023-06-15T08:09:10",
            "2023-6-15T08:09:10Z",
            "2023-06-15T08:09Z",
            "2023-06-15T08:09:10.Z",
            "2023-06-15T08:09:10.5ZZ",
            "２０２３-06-15T08:09:10Z",
            "0000-01-01T00:00:00Z",
            "2023-02-29T00:00:00Z",
            "2023-13-01T00:00:00Z",
            "2023-04-31T00:00:00Z",
            "2023-06-15T24:00:00Z",
            "2023-06-15T23:60:00Z",
            "2016-12-31T23:59:60Z",
            "2023-06-15T08:09:10+05:30",
            "2023-06-15T08:09:10-01",
            "9999-12-31T23:59:59.9995Z",
        ]:
            with self.subTest(text=text):
                with self.assertRaises(TimestampError):
                    parse_utc_timestamp_ms(text)

    def test_rejects_non_string(self) -> None:
        for value in [None, 0, b"2023-06-15T08:09:10Z"]:
            with self.subTest(value=value):
                with self.assertRaises(TimestampError):
                    parse_utc_timestamp_ms(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_utc_timestamp("not a timestamp")


if __name__ == "__main__":
    unittest.main()
