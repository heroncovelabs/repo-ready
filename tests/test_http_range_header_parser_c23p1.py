import unittest

from repo_ready.http_range_header_parser_c23p1 import (
    ByteRange,
    MalformedRangeError,
    RangeHeaderError,
    UnsatisfiableRangeError,
    parse_range_header,
)


class TestSatisfiableRanges(unittest.TestCase):
    def assert_ranges(self, header, total, expected):
        with self.subTest(header=header, total=total):
            self.assertEqual(parse_range_header(header, total), expected)

    def test_closed_range(self) -> None:
        self.assert_ranges("bytes=0-499", 1000, [(0, 499)])
        self.assert_ranges("bytes=500-999", 1000, [(500, 999)])
        self.assert_ranges("bytes=0-0", 1000, [(0, 0)])
        self.assert_ranges("bytes=999-999", 1000, [(999, 999)])

    def test_closed_range_end_is_clamped(self) -> None:
        self.assert_ranges("bytes=0-1000", 1000, [(0, 999)])
        self.assert_ranges("bytes=900-5000", 1000, [(900, 999)])

    def test_open_ended_range(self) -> None:
        self.assert_ranges("bytes=0-", 1000, [(0, 999)])
        self.assert_ranges("bytes=999-", 1000, [(999, 999)])

    def test_suffix_range(self) -> None:
        self.assert_ranges("bytes=-1", 1000, [(999, 999)])
        self.assert_ranges("bytes=-500", 1000, [(500, 999)])
        self.assert_ranges("bytes=-1000", 1000, [(0, 999)])
        self.assert_ranges("bytes=-5000", 1000, [(0, 999)])

    def test_multiple_ranges_keep_order_and_overlaps(self) -> None:
        self.assert_ranges(
            "bytes=500-600,0-99,50-150,-1",
            1000,
            [(500, 600), (0, 99), (50, 150), (999, 999)],
        )

    def test_unsatisfiable_members_are_skipped(self) -> None:
        self.assert_ranges("bytes=1000-,-0,0-1", 1000, [(0, 1)])

    def test_unit_case_whitespace_and_empty_elements(self) -> None:
        self.assert_ranges("BYTES=0-1", 10, [(0, 1)])
        self.assert_ranges(" \tbytes=0-1 ", 10, [(0, 1)])
        self.assert_ranges("bytes=, 0-1 ,\t, 2-3,", 10, [(0, 1), (2, 3)])

    def test_leading_zeros(self) -> None:
        self.assert_ranges("bytes=007-010", 100, [(7, 10)])
        self.assert_ranges("bytes=" + "0" * 5000 + "1-2", 100, [(1, 2)])

    def test_oversized_numbers(self) -> None:
        huge = "9" * 5000
        self.assert_ranges(f"bytes=0-{huge}", 100, [(0, 99)])
        self.assert_ranges(f"bytes=-{huge}", 100, [(0, 99)])

    def test_byte_range_fields_and_length(self) -> None:
        (result,) = parse_range_header("bytes=10-19", 100)
        self.assertIsInstance(result, ByteRange)
        self.assertEqual((result.start, result.end, result.length), (10, 19, 10))


class TestUnsatisfiableRanges(unittest.TestCase):
    def test_no_overlap_with_entity(self) -> None:
        cases = [
            ("bytes=1000-", 1000),
            ("bytes=1000-2000", 1000),
            ("bytes=-0", 1000),
            ("bytes=2000-,-0", 1000),
            ("bytes=" + "9" * 5000 + "-", 1000),
            ("bytes=0-", 0),
            ("bytes=0-0", 0),
            ("bytes=-1", 0),
        ]
        for header, total in cases:
            with self.subTest(header=header, total=total):
                with self.assertRaises(UnsatisfiableRangeError):
                    parse_range_header(header, total)


class TestMalformedRanges(unittest.TestCase):
    def test_rejected_headers(self) -> None:
        headers = [
            "",
            "bytes",
            "bytes=",
            "bytes=,",
            "items=0-1",
            "0-1",
            "bytes =0-1",
            "bytes=-",
            "bytes=1",
            "bytes=a-b",
            "bytes=1-2-3",
            "bytes=--1",
            "bytes=+1-2",
            "bytes=1 -2",
            "bytes=1- 2",
            "bytes=1.0-2",
            "bytes=1_0-20",
            "bytes=\u0661-\u0662",
            "bytes=0-1\n",
            "bytes=5-4",
            "bytes=" + "9" * 5000 + "-" + "8" * 5000,
            "bytes=0-1,bytes=2-3",
            "bytes=0-1,x",
        ]
        for header in headers:
            with self.subTest(header=header):
                with self.assertRaises(MalformedRangeError):
                    parse_range_header(header, 1000)

    def test_reversed_range_is_malformed_even_past_the_end(self) -> None:
        with self.assertRaises(MalformedRangeError):
            parse_range_header("bytes=3000-2000", 1000)

    def test_errors_share_a_value_error_base(self) -> None:
        self.assertTrue(issubclass(RangeHeaderError, ValueError))
        self.assertTrue(issubclass(MalformedRangeError, RangeHeaderError))
        self.assertTrue(issubclass(UnsatisfiableRangeError, RangeHeaderError))


class TestArgumentValidation(unittest.TestCase):
    def test_negative_length(self) -> None:
        with self.assertRaises(ValueError):
            parse_range_header("bytes=0-", -1)

    def test_wrong_types(self) -> None:
        for header, total in [(None, 10), (b"bytes=0-1", 10), ("bytes=0-1", 1.5),
                              ("bytes=0-1", True), ("bytes=0-1", None)]:
            with self.subTest(header=header, total=total):
                with self.assertRaises(TypeError):
                    parse_range_header(header, total)


if __name__ == "__main__":
    unittest.main()
