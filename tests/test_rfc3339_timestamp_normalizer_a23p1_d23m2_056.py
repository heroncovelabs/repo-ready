import unittest

from repo_ready.rfc3339_timestamp_normalizer_a23p1_d23m2_056 import (
    Rfc3339Error,
    normalize_many,
    normalize_rfc3339,
    parse_rfc3339,
)


class TestNormalize(unittest.TestCase):
    def test_happy_paths(self) -> None:
        cases = {
            "2024-01-02T03:04:05Z": "2024-01-02T03:04:05Z",
            "2024-01-02t03:04:05z": "2024-01-02T03:04:05Z",
            "2024-01-02T03:04:05+00:00": "2024-01-02T03:04:05Z",
            "2024-01-02T03:04:05-00:00": "2024-01-02T03:04:05Z",
            "2024-01-02T03:04:05+05:30": "2024-01-01T21:34:05Z",
            "2024-01-02T03:04:05-08:00": "2024-01-02T11:04:05Z",
            "2024-01-02T03:04:05.500Z": "2024-01-02T03:04:05.5Z",
            "2024-01-02T03:04:05.000Z": "2024-01-02T03:04:05Z",
            "2024-01-02T03:04:05.123456789Z": None,
            "2024-01-02T03:04:05.123456000Z": "2024-01-02T03:04:05.123456Z",
        }
        for src, want in cases.items():
            if want is None:
                with self.assertRaises(Rfc3339Error):
                    normalize_rfc3339(src)
            else:
                self.assertEqual(normalize_rfc3339(src), want)

    def test_day_rollover(self) -> None:
        self.assertEqual(normalize_rfc3339("2023-12-31T23:30:00-01:00"), "2024-01-01T00:30:00Z")
        self.assertEqual(normalize_rfc3339("2024-03-01T00:30:00+01:00"), "2024-02-29T23:30:00Z")

    def test_parse_is_utc(self) -> None:
        self.assertEqual(parse_rfc3339("2024-01-02T03:04:05+01:00").utcoffset().total_seconds(), 0)

    def test_idempotent(self) -> None:
        once = normalize_rfc3339("2024-06-01T10:00:00.25+02:00")
        self.assertEqual(normalize_rfc3339(once), once)

    def test_many(self) -> None:
        self.assertEqual(
            normalize_many(["2024-01-01T00:00:00+01:00", "2024-01-01T00:00:00Z"]),
            ["2023-12-31T23:00:00Z", "2024-01-01T00:00:00Z"],
        )
        with self.assertRaises(Rfc3339Error):
            normalize_many(["2024-01-01T00:00:00Z", "bad"])

    def test_invalid(self) -> None:
        bad = [
            "",
            "2024-01-02",
            "2024-01-02T03:04:05",
            "2024-01-02 03:04:05Z",
            " 2024-01-02T03:04:05Z",
            "2024-01-02T03:04:05Z\n",
            "2024-13-02T03:04:05Z",
            "2023-02-29T03:04:05Z",
            "2024-01-02T24:00:00Z",
            "2024-01-02T03:60:05Z",
            "2024-01-02T03:04:60Z",
            "2024-01-02T03:04:05.Z",
            "2024-01-02T03:04:05+0530",
            "2024-01-02T03:04:05+24:00",
            "2024-01-02T03:04:05+05:60",
            "2024-01-02T03:04:05.1234567Z",
            "0001-01-01T00:00:00+01:00",
            "9999-12-31T23:59:59-01:00",
            "2024-01-02T0３:04:05Z",
        ]
        for src in bad:
            with self.subTest(src=src):
                with self.assertRaises(Rfc3339Error):
                    normalize_rfc3339(src)

    def test_non_string(self) -> None:
        for v in (None, 5, b"2024-01-02T03:04:05Z"):
            with self.assertRaises(Rfc3339Error):
                normalize_rfc3339(v)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(Rfc3339Error, ValueError))


if __name__ == "__main__":
    unittest.main()
