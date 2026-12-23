import unittest

from repo_ready.human_byte_size_codec_a23p1 import (
    BINARY_UNITS,
    DECIMAL_UNITS,
    format_byte_size,
    parse_byte_size,
)


class TestParseByteSize(unittest.TestCase):
    def test_plain_bytes(self) -> None:
        self.assertEqual(parse_byte_size("0"), 0)
        self.assertEqual(parse_byte_size("512"), 512)
        self.assertEqual(parse_byte_size("512 B"), 512)
        self.assertEqual(parse_byte_size("512B"), 512)

    def test_binary_units(self) -> None:
        self.assertEqual(parse_byte_size("1KiB"), 1024)
        self.assertEqual(parse_byte_size("1 KiB"), 1024)
        self.assertEqual(parse_byte_size("2 MiB"), 2 * 1024**2)
        self.assertEqual(parse_byte_size("1 GiB"), 1073741824)
        self.assertEqual(parse_byte_size("1.5 GiB"), 1610612736)

    def test_decimal_units(self) -> None:
        self.assertEqual(parse_byte_size("1 KB"), 1000)
        self.assertEqual(parse_byte_size("1.5 MB"), 1500000)
        self.assertEqual(parse_byte_size("3 GB"), 3000000000)

    def test_fractions_resolving_to_whole_bytes(self) -> None:
        self.assertEqual(parse_byte_size("1.5 KiB"), 1536)
        self.assertEqual(parse_byte_size("0.5 KiB"), 512)
        self.assertEqual(parse_byte_size("1.25 KB"), 1250)
        self.assertEqual(parse_byte_size("0.001 KB"), 1)
        self.assertEqual(parse_byte_size("2.0 B"), 2)

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_byte_size("  10 KiB  "), 10240)

    def test_large_values_are_exact(self) -> None:
        self.assertEqual(parse_byte_size("12345678901234567890123 GB"), 12345678901234567890123 * 10**9)

    def test_rejects_non_string(self) -> None:
        for bad in (1024, None, 1.5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_byte_size(bad)  # type: ignore[arg-type]

    def test_rejects_empty_and_malformed(self) -> None:
        for bad in ("", "   ", "KiB", "-1 KiB", "+1 KiB", "1.5.5 KiB", ".5 KiB", "5. KiB",
                    "1e3", "1_000", "1 KiB extra", "1 2 KiB", "1.5"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_byte_size(bad)

    def test_rejects_unknown_units(self) -> None:
        for bad in ("1 K", "1 kib", "1 kB", "1 Kb", "1 mb", "1 bytes"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_byte_size(bad)

    def test_rejects_fractional_bytes(self) -> None:
        for bad in ("0.1 B", "0.0001 KB", "1.0001 KiB", "0.5 B"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_byte_size(bad)


class TestFormatByteSize(unittest.TestCase):
    def test_zero_and_small_values_in_bytes(self) -> None:
        self.assertEqual(format_byte_size(0), "0 B")
        self.assertEqual(format_byte_size(512), "512 B")
        self.assertEqual(format_byte_size(1000), "1000 B")

    def test_binary_exact_values(self) -> None:
        self.assertEqual(format_byte_size(1024), "1 KiB")
        self.assertEqual(format_byte_size(1536), "1.5 KiB")
        self.assertEqual(format_byte_size(1048576), "1 MiB")
        self.assertEqual(format_byte_size(1073741824), "1 GiB")
        self.assertEqual(format_byte_size(3 * 1024**3 + 512 * 1024**2), "3.5 GiB")
        self.assertEqual(format_byte_size(2**40), "1024 GiB")

    def test_decimal_exact_values(self) -> None:
        self.assertEqual(format_byte_size(949, system="decimal"), "949 B")
        self.assertEqual(format_byte_size(999, system="decimal"), "1 KB")
        self.assertEqual(format_byte_size(1000, system="decimal"), "1 KB")
        self.assertEqual(format_byte_size(1500000, system="decimal"), "1.5 MB")
        self.assertEqual(format_byte_size(2500000000, system="decimal"), "2.5 GB")

    def test_precision_controls_decimals(self) -> None:
        self.assertEqual(format_byte_size(1025), "1 KiB")
        self.assertEqual(format_byte_size(1025, precision=3), "1.001 KiB")
        self.assertEqual(format_byte_size(1536, precision=0), "2 KiB")
        self.assertEqual(format_byte_size(1536, precision=10), "1.5 KiB")

    def test_rounds_half_up(self) -> None:
        self.assertEqual(format_byte_size(1280, precision=1), "1.3 KiB")
        self.assertEqual(format_byte_size(1280, precision=0), "1 KiB")

    def test_carries_into_larger_unit(self) -> None:
        self.assertEqual(format_byte_size(1048575), "1 MiB")
        self.assertEqual(format_byte_size(999999, system="decimal"), "1 MB")

    def test_round_trip_for_exact_values(self) -> None:
        for n in (1536, 2 * 1024**2, 1500000, 3000000000):
            system = "decimal" if n in (1500000, 3000000000) else "binary"
            with self.subTest(n=n):
                self.assertEqual(parse_byte_size(format_byte_size(n, system=system)), n)

    def test_unit_tables(self) -> None:
        self.assertEqual(BINARY_UNITS["GiB"], 1024**3)
        self.assertEqual(DECIMAL_UNITS["GB"], 10**9)

    def test_rejects_bad_num_bytes(self) -> None:
        for bad in (-1, 1.0, "1", True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError if not isinstance(bad, int) or isinstance(bad, bool) else ValueError):
                    format_byte_size(bad)  # type: ignore[arg-type]

    def test_rejects_bad_system(self) -> None:
        with self.assertRaises(ValueError):
            format_byte_size(1024, system="si")

    def test_rejects_bad_precision(self) -> None:
        with self.assertRaises(ValueError):
            format_byte_size(1024, precision=-1)
        with self.assertRaises(ValueError):
            format_byte_size(1024, precision=11)
        with self.assertRaises(TypeError):
            format_byte_size(1024, precision=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_byte_size(1024, precision=1.0)  # type: ignore[arg-type]

    def test_system_and_precision_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            format_byte_size(1024, "decimal")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
