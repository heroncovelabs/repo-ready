import unittest

from repo_ready.http_range_header_parser_m23p1 import (
    ByteRange,
    InvalidRangeHeaderError,
    RangeHeaderError,
    RangeNotSatisfiableError,
    parse_range_header,
)


def slices(header, total_length):
    return [(r.start, r.end) for r in parse_range_header(header, total_length)]


class TestHappyPaths(unittest.TestCase):
    def test_closed_range(self) -> None:
        self.assertEqual(slices("bytes=0-499", 1000), [(0, 499)])

    def test_open_ended_range(self) -> None:
        self.assertEqual(slices("bytes=500-", 1000), [(500, 999)])

    def test_suffix_range(self) -> None:
        self.assertEqual(slices("bytes=-200", 1000), [(800, 999)])

    def test_single_byte(self) -> None:
        self.assertEqual(slices("bytes=7-7", 10), [(7, 7)])

    def test_returns_byte_range_objects(self) -> None:
        result = parse_range_header("bytes=10-19", 100)
        self.assertEqual(result, [ByteRange(10, 19)])
        self.assertEqual(result[0].length, 10)

    def test_multiple_ranges_preserve_request_order(self) -> None:
        self.assertEqual(
            slices("bytes=500-599,0-99,-50", 1000),
            [(500, 599), (0, 99), (950, 999)],
        )

    def test_overlapping_ranges_are_not_merged(self) -> None:
        self.assertEqual(slices("bytes=0-10,5-15", 100), [(0, 10), (5, 15)])

    def test_whitespace_around_commas_and_header(self) -> None:
        self.assertEqual(slices("  bytes=0-1 , 3-4\t", 10), [(0, 1), (3, 4)])

    def test_unit_is_case_insensitive(self) -> None:
        self.assertEqual(slices("Bytes=0-0", 5), [(0, 0)])
        self.assertEqual(slices("BYTES=0-0", 5), [(0, 0)])

    def test_empty_list_elements_are_ignored(self) -> None:
        self.assertEqual(slices("bytes=,0-1,,2-3,", 10), [(0, 1), (2, 3)])

    def test_leading_zeros_accepted(self) -> None:
        self.assertEqual(slices("bytes=007-010", 100), [(7, 10)])

    def test_deterministic_output(self) -> None:
        header = "bytes=0-9,-5,20-"
        first = parse_range_header(header, 30)
        self.assertEqual(first, parse_range_header(header, 30))
        self.assertEqual(first, [ByteRange(0, 9), ByteRange(25, 29), ByteRange(20, 29)])


class TestEdgeCases(unittest.TestCase):
    def test_end_clamped_to_last_byte(self) -> None:
        self.assertEqual(slices("bytes=900-5000", 1000), [(900, 999)])

    def test_suffix_longer_than_entity_covers_whole_entity(self) -> None:
        self.assertEqual(slices("bytes=-5000", 1000), [(0, 999)])

    def test_suffix_equal_to_entity(self) -> None:
        self.assertEqual(slices("bytes=-1000", 1000), [(0, 999)])

    def test_last_byte_only(self) -> None:
        self.assertEqual(slices("bytes=999-", 1000), [(999, 999)])
        self.assertEqual(slices("bytes=-1", 1000), [(999, 999)])

    def test_one_byte_entity(self) -> None:
        self.assertEqual(slices("bytes=0-", 1), [(0, 0)])
        self.assertEqual(slices("bytes=0-100", 1), [(0, 0)])

    def test_unsatisfiable_ranges_dropped_when_others_satisfiable(self) -> None:
        self.assertEqual(slices("bytes=2000-3000,0-9,-0", 1000), [(0, 9)])

    def test_large_positions(self) -> None:
        big = 10**18
        self.assertEqual(slices(f"bytes={big - 10}-", big), [(big - 10, big - 1)])

    def test_byte_range_length(self) -> None:
        self.assertEqual(ByteRange(0, 0).length, 1)
        self.assertEqual(ByteRange(5, 14).length, 10)


class TestNotSatisfiable(unittest.TestCase):
    def test_unsatisfiable_cases(self) -> None:
        cases = [
            ("bytes=1000-", 1000),
            ("bytes=1000-1999", 1000),
            ("bytes=5000-6000", 1000),
            ("bytes=-0", 1000),
            ("bytes=0-", 0),
            ("bytes=-5", 0),
            ("bytes=0-0", 0),
            ("bytes=1000-,2000-2001,-0", 1000),
        ]
        for header, total in cases:
            with self.subTest(header=header, total=total):
                with self.assertRaises(RangeNotSatisfiableError):
                    parse_range_header(header, total)

    def test_is_range_header_error_and_value_error(self) -> None:
        with self.assertRaises(RangeHeaderError):
            parse_range_header("bytes=10-", 5)
        with self.assertRaises(ValueError):
            parse_range_header("bytes=10-", 5)


class TestInvalidHeaders(unittest.TestCase):
    def test_malformed_headers(self) -> None:
        cases = [
            "",
            "   ",
            "bytes",
            "bytes=",
            "bytes=,",
            " , ",
            "items=0-1",
            "bytes 0-1",
            "=0-1",
            "bytes=5",
            "bytes=-",
            "bytes=a-b",
            "bytes=1-a",
            "bytes=-a",
            "bytes=1-2-3",
            "bytes=--5",
            "bytes=+1-2",
            "bytes=-+5",
            "bytes=1.5-2",
            "bytes=1 -2",
            "bytes=1- 2",
            "bytes=١-٢",
            "bytes=10-5",
            "bytes=0-1,5",
            "bytes=0-1,9-3",
        ]
        for header in cases:
            with self.subTest(header=header):
                with self.assertRaises(InvalidRangeHeaderError):
                    parse_range_header(header, 1000)

    def test_syntax_error_wins_over_unsatisfiable(self) -> None:
        with self.assertRaises(InvalidRangeHeaderError):
            parse_range_header("bytes=5000-,x-1", 1000)

    def test_invalid_is_range_header_error(self) -> None:
        with self.assertRaises(RangeHeaderError):
            parse_range_header("nope", 10)


class TestArgumentValidation(unittest.TestCase):
    def test_header_must_be_str(self) -> None:
        for header in (None, b"bytes=0-1", 5):
            with self.subTest(header=header):
                with self.assertRaises(TypeError):
                    parse_range_header(header, 10)  # type: ignore[arg-type]

    def test_total_length_must_be_int(self) -> None:
        for total in (None, 10.0, "10", True, False):
            with self.subTest(total=total):
                with self.assertRaises(TypeError):
                    parse_range_header("bytes=0-1", total)  # type: ignore[arg-type]

    def test_total_length_must_be_non_negative(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_range_header("bytes=0-1", -1)
        self.assertNotIsInstance(ctx.exception, RangeHeaderError)


if __name__ == "__main__":
    unittest.main()
