import unittest

from repo_ready.rfc3339_timestamp_normalizer_m23p1 import (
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
            "2024-01-01T00:00:00+14:00": "2023-12-31T10:00:00Z",
            "2024-03-01T00:30:00+01:00": "2024-02-29T23:30:00Z",
            "2023-12-31T23:30:00-01:00": "2024-01-01T00:30:00Z",
        }
        for src, want in cases.items():
            with self.subTest(src=src):
                self.assertEqual(normalize_rfc3339(src), want)

    def test_fractions(self) -> None:
        self.assertEqual(normalize_rfc3339("2024-01-02T03:04:05.500Z"), "2024-01-02T03:04:05.5Z")
        self.assertEqual(normalize_rfc3339("2024-01-02T03:04:05.000Z"), "2024-01-02T03:04:05Z")
        self.assertEqual(
            normalize_rfc3339("2024-01-02T03:04:05.123456789+01:00"),
            "2024-01-02T02:04:05.123456789Z",
        )

    def test_idempotent(self) -> None:
        once = normalize_rfc3339("2024-06-01T12:00:00.250+02:00")
        self.assertEqual(normalize_rfc3339(once), once)

    def test_parse_returns_utc(self) -> None:
        dt, frac = parse_rfc3339("2024-01-02T03:04:05.25+01:00")
        self.assertEqual(dt.utcoffset().total_seconds(), 0)
        self.assertEqual(dt.hour, 2)
        self.assertEqual(frac, "25")

    def test_many(self) -> None:
        self.assertEqual(
            normalize_many(["2024-01-01T00:00:00+01:00", "2024-01-01T00:00:00Z"]),
            ["2023-12-31T23:00:00Z", "2024-01-01T00:00:00Z"],
        )
        self.assertEqual(normalize_many([]), [])
        with self.assertRaises(ValueError):
            normalize_many(["2024-01-01T00:00:00Z", "bad"])

    def test_invalid(self) -> None:
        bad = [
            "",
            "garbage",
            " 2024-01-02T03:04:05Z",
            "2024-01-02T03:04:05Z\n",
            "2024-01-02T03:04:05",
            "2024-01-02 03:04:05Z",
            "2024-01-02T03:04:05.Z",
            "2024-01-02T03:04Z",
            "2024-1-2T03:04:05Z",
            "2024-13-01T00:00:00Z",
            "2023-02-29T00:00:00Z",
            "2024-01-02T24:00:00Z",
            "2024-01-02T03:60:00Z",
            "2024-01-02T23:59:60Z",
            "2024-01-02T03:04:05+0530",
            "2024-01-02T03:04:05+24:00",
            "2024-01-02T03:04:05+05:60",
            "2024-01-02T03:04:05+5:30",
            "2024-01-02T03:04:05Z+01:00",
            "2024-01-02T03:04:05\u0661Z",
            "0001-01-01T00:00:00+01:00",
            "9999-12-31T23:59:59-01:00",
        ]
        for src in bad:
            with self.subTest(src=src):
                with self.assertRaises(ValueError):
                    normalize_rfc3339(src)

    def test_non_string(self) -> None:
        for v in (None, 123, b"2024-01-02T03:04:05Z"):
            with self.subTest(v=v):
                with self.assertRaises(ValueError):
                    normalize_rfc3339(v)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
