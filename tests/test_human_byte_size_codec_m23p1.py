import unittest

from repo_ready.human_byte_size_codec_m23p1 import (
    BINARY_UNITS,
    DECIMAL_UNITS,
    SYSTEMS,
    format_byte_size,
    parse_byte_size,
)


class TestParseByteSize(unittest.TestCase):
    def test_plain_bytes(self) -> None:
        self.assertEqual(parse_byte_size("0"), 0)
        self.assertEqual(parse_byte_size("10"), 10)
        self.assertEqual(parse_byte_size("10 B"), 10)
        self.assertEqual(parse_byte_size("1.0 B"), 1)

    def test_binary_units(self) -> None:
        self.assertEqual(parse_byte_size("1 KiB"), 1024)
        self.assertEqual(parse_byte_size("1.5 KiB"), 1536)
        self.assertEqual(parse_byte_size("2MiB"), 2 * 1024**2)
        self.assertEqual(parse_byte_size("3 GiB"), 3 * 1024**3)
        self.assertEqual(parse_byte_size("0.5 KiB"), 512)

    def test_decimal_units(self) -> None:
        self.assertEqual(parse_byte_size("1 KB"), 1000)
        self.assertEqual(parse_byte_size("1.5 MB"), 1_500_000)
        self.assertEqual(parse_byte_size("2GB"), 2_000_000_000)
        self.assertEqual(parse_byte_size("1.25 KB"), 1250)

    def test_unit_names_are_case_insensitive(self) -> None:
        self.assertEqual(parse_byte_size("1 kib"), 1024)
        self.assertEqual(parse_byte_size("1 KIB"), 1024)
        self.assertEqual(parse_byte_size("1 kb"), 1000)
        self.assertEqual(parse_byte_size("1 gB"), 1_000_000_000)
        self.assertEqual(parse_byte_size("1 b"), 1)

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_byte_size("  2 MB  "), 2_000_000)
        self.assertEqual(parse_byte_size("\t4\tKiB\n"), 4096)

    def test_exact_large_values(self) -> None:
        self.assertEqual(parse_byte_size("1.000000001 GB"), 1_000_000_001)
        self.assertEqual(parse_byte_size("123456789012345678901234567890 B"), 123456789012345678901234567890)

    def test_fraction_with_trailing_zeros_is_exact(self) -> None:
        self.assertEqual(parse_byte_size("1.10 KB"), 1100)
        self.assertEqual(parse_byte_size("1.000 KiB"), 1024)

    def test_fraction_not_whole_bytes_is_rejected(self) -> None:
        for text in ("0.5 B", "1.0001 B", "1.5", "1.0001 KiB", "0.0001 KB"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_byte_size(text)

    def test_empty_input_is_rejected(self) -> None:
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=repr(text)), self.assertRaises(ValueError):
                parse_byte_size(text)

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 10, 1.5, b"1 KiB"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_byte_size(value)  # type: ignore[arg-type]

    def test_malformed_input_is_rejected(self) -> None:
        for text in ("KiB", "-1 B", "+1 KB", "1e3", "1 KiB extra", "1..5 KB", ".5 KB", "1.", "1 K B", "1 2 KB"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_byte_size(text)

    def test_unknown_unit_is_rejected(self) -> None:
        for text in ("1 TB", "1 KI", "1 KiBB", "1 bytes", "1 PiB"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_byte_size(text)


class TestFormatByteSize(unittest.TestCase):
    def test_zero_and_small_values_use_bytes(self) -> None:
        self.assertEqual(format_byte_size(0), "0 B")
        self.assertEqual(format_byte_size(1), "1 B")
        self.assertEqual(format_byte_size(1023), "1023 B")
        self.assertEqual(format_byte_size(999, system="decimal"), "999 B")

    def test_binary_exact_units(self) -> None:
        self.assertEqual(format_byte_size(1024), "1 KiB")
        self.assertEqual(format_byte_size(1024**2), "1 MiB")
        self.assertEqual(format_byte_size(1024**3), "1 GiB")
        self.assertEqual(format_byte_size(5 * 1024**2), "5 MiB")

    def test_binary_fractions(self) -> None:
        self.assertEqual(format_byte_size(1536), "1.5 KiB")
        self.assertEqual(format_byte_size(1610612736), "1.5 GiB")
        self.assertEqual(format_byte_size(1025), "1 KiB")
        self.assertEqual(format_byte_size(1152), "1.13 KiB")

    def test_decimal_exact_units(self) -> None:
        self.assertEqual(format_byte_size(1000, system="decimal"), "1 KB")
        self.assertEqual(format_byte_size(1_000_000, system="decimal"), "1 MB")
        self.assertEqual(format_byte_size(3_000_000_000, system="decimal"), "3 GB")

    def test_decimal_fractions(self) -> None:
        self.assertEqual(format_byte_size(1500, system="decimal"), "1.5 KB")
        self.assertEqual(format_byte_size(1_234_567, system="decimal"), "1.23 MB")

    def test_binary_is_default_system(self) -> None:
        self.assertEqual(format_byte_size(1000), "1000 B")
        self.assertEqual(format_byte_size(1000), format_byte_size(1000, system="binary"))

    def test_rounds_half_up_to_two_decimals(self) -> None:
        # 1024 * 1.125 = 1152 -> 1.125 rounds up to 1.13 (half up).
        self.assertEqual(format_byte_size(1152), "1.13 KiB")
        # 1.004 KiB rounds down to 1 KiB.
        self.assertEqual(format_byte_size(1028), "1 KiB")
        # 1029 bytes is 1.0049 KiB, below the half-way point, so it rounds down.
        self.assertEqual(format_byte_size(1029), "1 KiB")
        # 1.006 KiB (1030 bytes) rounds to 1.01 KiB.
        self.assertEqual(format_byte_size(1030), "1.01 KiB")
        # 1005 bytes is exactly 1.005 KB, a half, so it rounds up to 1.01 KB.
        self.assertEqual(format_byte_size(1005, system="decimal"), "1.01 KB")
        self.assertEqual(format_byte_size(1004, system="decimal"), "1 KB")
        self.assertEqual(format_byte_size(1006, system="decimal"), "1.01 KB")

    def test_rollover_to_next_unit_after_rounding(self) -> None:
        # 1048575 bytes is 1023.999 KiB, which rounds up to 1024.00 KiB = 1 MiB.
        self.assertEqual(format_byte_size(1048575), "1 MiB")
        self.assertEqual(format_byte_size(1048574), "1 MiB")
        self.assertEqual(format_byte_size(1048000), "1023.44 KiB")
        self.assertEqual(format_byte_size(999_999, system="decimal"), "1 MB")
        self.assertEqual(format_byte_size(999_994, system="decimal"), "999.99 KB")
        self.assertEqual(format_byte_size(999_500, system="decimal"), "999.5 KB")

    def test_largest_unit_has_no_upper_limit(self) -> None:
        self.assertEqual(format_byte_size(1024**4), "1024 GiB")
        self.assertEqual(format_byte_size(10**12, system="decimal"), "1000 GB")

    def test_round_trip_for_exact_values(self) -> None:
        for text, system in (("1.5 KiB", "binary"), ("2 MiB", "binary"), ("3 GB", "decimal"), ("1.25 MB", "decimal")):
            with self.subTest(text=text):
                self.assertEqual(format_byte_size(parse_byte_size(text), system=system), text)

    def test_negative_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_byte_size(-1)

    def test_non_int_is_rejected(self) -> None:
        for value in (1.0, "1024", None, True, False):
            with self.subTest(value=value), self.assertRaises(ValueError):
                format_byte_size(value)  # type: ignore[arg-type]

    def test_unknown_system_is_rejected(self) -> None:
        for system in ("si", "", "Binary", "DECIMAL"):
            with self.subTest(system=system), self.assertRaises(ValueError):
                format_byte_size(1024, system=system)

    def test_system_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            format_byte_size(1024, "decimal")  # type: ignore[misc]


class TestUnitTables(unittest.TestCase):
    def test_tables(self) -> None:
        self.assertEqual(BINARY_UNITS, (("B", 1), ("KiB", 1024), ("MiB", 1024**2), ("GiB", 1024**3)))
        self.assertEqual(DECIMAL_UNITS, (("B", 1), ("KB", 1000), ("MB", 10**6), ("GB", 10**9)))
        self.assertEqual(SYSTEMS, ("binary", "decimal"))


if __name__ == "__main__":
    unittest.main()
