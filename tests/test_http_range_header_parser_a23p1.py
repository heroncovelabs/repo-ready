import unittest

from repo_ready.http_range_header_parser_a23p1 import (
    RangeParseError,
    UnsatisfiableRangeError,
    parse_range_header,
)


class TestParse(unittest.TestCase):
    def test_closed(self) -> None:
        self.assertEqual(parse_range_header("bytes=0-499", 1000), [(0, 499)])

    def test_open_ended(self) -> None:
        self.assertEqual(parse_range_header("bytes=500-", 1000), [(500, 999)])

    def test_suffix(self) -> None:
        self.assertEqual(parse_range_header("bytes=-100", 1000), [(900, 999)])

    def test_suffix_larger_than_entity(self) -> None:
        self.assertEqual(parse_range_header("bytes=-5000", 1000), [(0, 999)])

    def test_end_clamped(self) -> None:
        self.assertEqual(parse_range_header("bytes=900-5000", 1000), [(900, 999)])

    def test_multiple_in_order_with_spaces(self) -> None:
        self.assertEqual(
            parse_range_header(" bytes=5-9 , 0-1,-2 ", 100),
            [(5, 9), (0, 1), (98, 99)],
        )

    def test_unit_case_insensitive(self) -> None:
        self.assertEqual(parse_range_header("Bytes=0-0", 1), [(0, 0)])

    def test_unsatisfiable_spec_dropped_when_others_ok(self) -> None:
        self.assertEqual(parse_range_header("bytes=500-600,0-1", 100), [(0, 1)])

    def test_single_byte_last(self) -> None:
        self.assertEqual(parse_range_header("bytes=99-99", 100), [(99, 99)])

    def test_deterministic(self) -> None:
        a = parse_range_header("bytes=1-2,4-", 10)
        self.assertEqual(a, parse_range_header("bytes=1-2,4-", 10))


class TestErrors(unittest.TestCase):
    def test_unsatisfiable(self) -> None:
        for h in ("bytes=100-", "bytes=100-200", "bytes=-0"):
            with self.assertRaises(UnsatisfiableRangeError):
                parse_range_header(h, 100)

    def test_zero_length_entity(self) -> None:
        for h in ("bytes=0-", "bytes=-5", "bytes=0-0"):
            with self.assertRaises(UnsatisfiableRangeError):
                parse_range_header(h, 0)

    def test_malformed(self) -> None:
        bad = [
            "",
            "bytes",
            "bytes=",
            "items=0-1",
            "0-1",
            "bytes=-",
            "bytes=5-2",
            "bytes=a-b",
            "bytes=1-2-3",
            "bytes=1",
            "bytes=0-1,",
            "bytes=,0-1",
            "bytes=0-1,,2-3",
            "bytes=+1-2",
            "bytes=1 -2",
            "bytes=-1-",
            "bytes=\u0661-2",
        ]
        for h in bad:
            with self.subTest(h=h):
                with self.assertRaises(RangeParseError):
                    parse_range_header(h, 100)

    def test_malformed_not_unsatisfiable(self) -> None:
        with self.assertRaises(RangeParseError) as ctx:
            parse_range_header("bytes=5-2", 100)
        self.assertNotIsInstance(ctx.exception, UnsatisfiableRangeError)

    def test_bad_total_length(self) -> None:
        for t in (-1, True, 1.5, "10"):
            with self.assertRaises(RangeParseError):
                parse_range_header("bytes=0-1", t)  # type: ignore[arg-type]

    def test_bad_header_type(self) -> None:
        with self.assertRaises(RangeParseError):
            parse_range_header(None, 10)  # type: ignore[arg-type]

    def test_is_value_error(self) -> None:
        self.assertTrue(issubclass(UnsatisfiableRangeError, ValueError))


if __name__ == "__main__":
    unittest.main()
