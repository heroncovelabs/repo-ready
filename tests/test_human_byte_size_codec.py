import unittest

from repo_ready.human_byte_size_codec import (
    ByteSizeError,
    format_byte_size,
    parse_byte_size,
)


class TestParseByteSize(unittest.TestCase):
    def test_bare_number_is_bytes(self) -> None:
        self.assertEqual(parse_byte_size("0"), 0)
        self.assertEqual(parse_byte_size("4096"), 4096)

    def test_explicit_bytes_unit(self) -> None:
        self.assertEqual(parse_byte_size("512 B"), 512)
        self.assertEqual(parse_byte_size("512B"), 512)

    def test_binary_units(self) -> None:
        self.assertEqual(parse_byte_size("1 KiB"), 1024)
        self.assertEqual(parse_byte_size("3 MiB"), 3 * 1024**2)
        self.assertEqual(parse_byte_size("2 GiB"), 2 * 1024**3)

    def test_decimal_units(self) -> None:
        self.assertEqual(parse_byte_size("1 KB"), 1000)
        self.assertEqual(parse_byte_size("20MB"), 20_000_000)
        self.assertEqual(parse_byte_size("7 GB"), 7_000_000_000)

    def test_units_are_case_insensitive(self) -> None:
        self.assertEqual(parse_byte_size("1 kib"), 1024)
        self.assertEqual(parse_byte_size("1 kB"), 1000)
        self.assertEqual(parse_byte_size("1 GIB"), 1024**3)
        self.assertEqual(parse_byte_size("8 b"), 8)

    def test_exact_fractions(self) -> None:
        self.assertEqual(parse_byte_size("1.5 KiB"), 1536)
        self.assertEqual(parse_byte_size("0.5 KiB"), 512)
        self.assertEqual(parse_byte_size("1.25 MB"), 1_250_000)
        self.assertEqual(parse_byte_size("0.001 KB"), 1)
        self.assertEqual(parse_byte_size("2.000 B"), 2)

    def test_large_values_stay_exact(self) -> None:
        self.assertEqual(
            parse_byte_size("123456789.123456789 GB"), 123456789123456789
        )
        self.assertEqual(parse_byte_size("1048576 GiB"), 1024**5)

    def test_surrounding_whitespace_and_tab_separator(self) -> None:
        self.assertEqual(parse_byte_size("  2 KiB\n"), 2048)
        self.assertEqual(parse_byte_size("2\tKiB"), 2048)

    def test_fraction_not_whole_bytes_rejected(self) -> None:
        for text in ("0.1 KiB", "1.5 B", "0.0001 KB", "1.0000000001 GB"):
            with self.subTest(text=text):
                with self.assertRaises(ByteSizeError):
                    parse_byte_size(text)

    def test_unknown_unit_rejected(self) -> None:
        for text in ("1 TB", "1 TiB", "1 K", "1 bytes", "1 KiBB"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ByteSizeError, "unknown byte unit"):
                    parse_byte_size(text)

    def test_malformed_input_rejected(self) -> None:
        for text in (
            "",
            "   ",
            "KiB",
            "-1 KiB",
            "+1 KiB",
            ".5 KiB",
            "1. KiB",
            "1.2.3 KiB",
            "1e3 B",
            "1_000 B",
            "1,000 B",
            "1 K iB",
            "١ KiB",
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ByteSizeError, "malformed"):
                    parse_byte_size(text)

    def test_non_string_rejected(self) -> None:
        for value in (1024, 1.5, None, b"1 KiB"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ByteSizeError, "must be a string"):
                    parse_byte_size(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ByteSizeError, ValueError))


class TestFormatByteSize(unittest.TestCase):
    def test_bytes_are_integral(self) -> None:
        self.assertEqual(format_byte_size(0), "0 B")
        self.assertEqual(format_byte_size(1), "1 B")
        self.assertEqual(format_byte_size(1023), "1023 B")
        self.assertEqual(format_byte_size(999, binary=False), "999 B")

    def test_binary_units(self) -> None:
        self.assertEqual(format_byte_size(1024), "1 KiB")
        self.assertEqual(format_byte_size(1536), "1.5 KiB")
        self.assertEqual(format_byte_size(5 * 1024**2), "5 MiB")
        self.assertEqual(format_byte_size(3 * 1024**3), "3 GiB")

    def test_decimal_units(self) -> None:
        self.assertEqual(format_byte_size(1000, binary=False), "1 KB")
        self.assertEqual(format_byte_size(1024, binary=False), "1.02 KB")
        self.assertEqual(format_byte_size(1_250_000, binary=False), "1.25 MB")
        self.assertEqual(format_byte_size(7 * 10**9, binary=False), "7 GB")

    def test_largest_unit_is_gigabytes(self) -> None:
        self.assertEqual(format_byte_size(1024**4), "1024 GiB")
        self.assertEqual(format_byte_size(10**13, binary=False), "10000 GB")

    def test_trailing_zeros_trimmed(self) -> None:
        self.assertEqual(format_byte_size(1024 + 102), "1.1 KiB")
        self.assertEqual(format_byte_size(1100, binary=False, precision=4), "1.1 KB")

    def test_rounds_half_up(self) -> None:
        # 1005 / 1000 = 1.005 exactly; half up gives 1.01.
        self.assertEqual(format_byte_size(1005, binary=False), "1.01 KB")
        self.assertEqual(format_byte_size(1004, binary=False), "1 KB")
        self.assertEqual(format_byte_size(1500, binary=False, precision=0), "2 KB")
        self.assertEqual(format_byte_size(2500, binary=False, precision=0), "3 KB")

    def test_rounding_promotes_to_next_unit(self) -> None:
        self.assertEqual(format_byte_size(1024**2 - 1), "1 MiB")
        self.assertEqual(format_byte_size(999_999, binary=False), "1 MB")
        self.assertEqual(format_byte_size(1024**3 - 1), "1 GiB")

    def test_no_promotion_below_threshold(self) -> None:
        self.assertEqual(format_byte_size(1024**2 - 1, precision=4), "1023.999 KiB")
        self.assertEqual(
            format_byte_size(999_999, binary=False, precision=3), "999.999 KB"
        )

    def test_precision(self) -> None:
        size = 1024 + 123
        self.assertEqual(format_byte_size(size, precision=0), "1 KiB")
        self.assertEqual(format_byte_size(size, precision=1), "1.1 KiB")
        self.assertEqual(format_byte_size(size, precision=3), "1.12 KiB")
        self.assertEqual(format_byte_size(size, precision=6), "1.120117 KiB")

    def test_exact_for_huge_values(self) -> None:
        self.assertEqual(
            format_byte_size(10**30 + 5 * 10**8, binary=False, precision=12),
            "1000000000000000000000.5 GB",
        )

    def test_round_trip_when_exact(self) -> None:
        for size in (0, 1, 512, 1024, 1536, 3 * 1024**2, 5 * 1024**3 + 1024**3 // 4):
            with self.subTest(size=size):
                self.assertEqual(parse_byte_size(format_byte_size(size)), size)
        for size in (1000, 1_250_000, 7 * 10**9):
            with self.subTest(size=size):
                text = format_byte_size(size, binary=False)
                self.assertEqual(parse_byte_size(text), size)

    def test_invalid_size_rejected(self) -> None:
        for value in (1.0, "1024", None, True):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ByteSizeError, "size must be an int"):
                    format_byte_size(value)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ByteSizeError, "non-negative"):
            format_byte_size(-1)

    def test_invalid_precision_rejected(self) -> None:
        for value in (1.0, "2", None, False):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ByteSizeError, "precision must be an int"):
                    format_byte_size(1024, precision=value)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ByteSizeError, "non-negative"):
            format_byte_size(1024, precision=-1)


if __name__ == "__main__":
    unittest.main()
