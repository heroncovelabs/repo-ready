import unittest

from repo_ready.http_range_header_parser_n23p1 import (
    DEFAULT_MAX_RANGES,
    ByteRange,
    MalformedRangeError,
    RangeError,
    UnsatisfiableRangeError,
    parse_range_header,
)


class TestSingleRange(unittest.TestCase):
    def test_resolves_each_form(self) -> None:
        cases = {
            "bytes=0-0": ByteRange(0, 0),
            "bytes=0-499": ByteRange(0, 499),
            "bytes=500-999": ByteRange(500, 999),
            "bytes=999-999": ByteRange(999, 999),
            "bytes=0-": ByteRange(0, 999),
            "bytes=500-": ByteRange(500, 999),
            "bytes=999-": ByteRange(999, 999),
            "bytes=-1": ByteRange(999, 999),
            "bytes=-500": ByteRange(500, 999),
            "bytes=-1000": ByteRange(0, 999),
        }
        for header, expected in cases.items():
            with self.subTest(header=header):
                self.assertEqual(parse_range_header(header, 1000), [expected])

    def test_clamps_to_entity(self) -> None:
        cases = {
            "bytes=900-1000": ByteRange(900, 999),
            "bytes=0-5000": ByteRange(0, 999),
            "bytes=-5000": ByteRange(0, 999),
        }
        for header, expected in cases.items():
            with self.subTest(header=header):
                self.assertEqual(parse_range_header(header, 1000), [expected])

    def test_accepts_unit_case_whitespace_and_leading_zeros(self) -> None:
        for header in ("Bytes=1-2", "BYTES=1-2", " \tbytes=1-2 \t", "bytes=001-0002"):
            with self.subTest(header=header):
                self.assertEqual(parse_range_header(header, 10), [ByteRange(1, 2)])

    def test_handles_huge_numbers(self) -> None:
        huge = "9" * 10_000
        whole = [ByteRange(0, 9)]
        self.assertEqual(parse_range_header(f"bytes=0-{huge}", 10), whole)
        self.assertEqual(parse_range_header(f"bytes=-{huge}", 10), whole)
        self.assertEqual(parse_range_header(f"bytes={'0' * 10_000}-", 10), whole)
        with self.assertRaises(UnsatisfiableRangeError):
            parse_range_header(f"bytes={huge}-", 10)
        with self.assertRaises(MalformedRangeError):
            parse_range_header(f"bytes={huge}-{huge[:-1]}8", 10)


class TestMultipleRanges(unittest.TestCase):
    def test_keeps_request_order_and_overlaps(self) -> None:
        self.assertEqual(
            parse_range_header("bytes=-2, 0-3,2-5 ,\t0-3", 10),
            [ByteRange(8, 9), ByteRange(0, 3), ByteRange(2, 5), ByteRange(0, 3)],
        )

    def test_ignores_empty_list_elements(self) -> None:
        self.assertEqual(
            parse_range_header("bytes=, 0-1,, 3-4,", 10),
            [ByteRange(0, 1), ByteRange(3, 4)],
        )

    def test_drops_unsatisfiable_members(self) -> None:
        self.assertEqual(
            parse_range_header("bytes=20-30,-0,1-1,10-", 10), [ByteRange(1, 1)]
        )

    def test_one_malformed_member_voids_header(self) -> None:
        for header in ("bytes=0-1,x", "bytes=0-1,5-4", "bytes=20-,-"):
            with self.subTest(header=header):
                with self.assertRaises(MalformedRangeError):
                    parse_range_header(header, 10)

    def test_limits_range_count(self) -> None:
        allowed = "bytes=" + ",".join(["0-0"] * DEFAULT_MAX_RANGES)
        self.assertEqual(len(parse_range_header(allowed, 10)), DEFAULT_MAX_RANGES)
        with self.assertRaises(MalformedRangeError):
            parse_range_header(allowed + ",0-0", 10)
        with self.assertRaises(MalformedRangeError):
            parse_range_header("bytes=0-0,1-1", 10, max_ranges=1)


class TestErrors(unittest.TestCase):
    def test_rejects_malformed_headers(self) -> None:
        headers = (
            "",
            "bytes",
            "bytes=",
            "bytes=,",
            "0-1",
            "items=0-1",
            "bytes =0-1",
            "bytes=-",
            "bytes=5",
            "bytes=a-b",
            "bytes=5-4",
            "bytes=--1",
            "bytes=1-2-3",
            "bytes=+1-2",
            "bytes=1 - 2",
            "bytes=1_0-20",
            "bytes=0x1-2",
            "bytes=\u0661-\u0662",
            "bytes=0-1\n",
            "bytes=0-1;2-3",
        )
        for header in headers:
            with self.subTest(header=header):
                with self.assertRaises(MalformedRangeError):
                    parse_range_header(header, 10)

    def test_unsatisfiable_headers(self) -> None:
        cases = (
            ("bytes=10-", 10),
            ("bytes=10-20", 10),
            ("bytes=-0", 10),
            ("bytes=0-", 0),
            ("bytes=0-0", 0),
            ("bytes=-5", 0),
        )
        for header, total in cases:
            with self.subTest(header=header, total=total):
                with self.assertRaises(UnsatisfiableRangeError) as caught:
                    parse_range_header(header, total)
                self.assertEqual(caught.exception.total_length, total)
                self.assertEqual(caught.exception.content_range, f"bytes */{total}")

    def test_errors_share_a_value_error_base(self) -> None:
        for error in (MalformedRangeError, UnsatisfiableRangeError):
            with self.subTest(error=error):
                self.assertTrue(issubclass(error, RangeError))
                self.assertTrue(issubclass(error, ValueError))

    def test_rejects_invalid_arguments(self) -> None:
        calls = (
            (None, 10, {}),
            (b"bytes=0-1", 10, {}),
            ("bytes=0-1", -1, {}),
            ("bytes=0-1", 10.0, {}),
            ("bytes=0-1", True, {}),
            ("bytes=0-1", 10, {"max_ranges": 0}),
        )
        for header, total, options in calls:
            with self.subTest(header=header, total=total, options=options):
                with self.assertRaises(ValueError) as caught:
                    parse_range_header(header, total, **options)
                self.assertNotIsInstance(caught.exception, RangeError)


class TestByteRange(unittest.TestCase):
    def test_length_and_content_range(self) -> None:
        item = ByteRange(5, 9)
        self.assertEqual(item.length, 5)
        self.assertEqual(item.content_range(20), "bytes 5-9/20")

    def test_slices_entity_bytes(self) -> None:
        body = b"0123456789"
        for header, expected in (("bytes=2-4", b"234"), ("bytes=-3", b"789")):
            with self.subTest(header=header):
                (item,) = parse_range_header(header, len(body))
                self.assertEqual(body[item.start : item.end + 1], expected)


if __name__ == "__main__":
    unittest.main()
