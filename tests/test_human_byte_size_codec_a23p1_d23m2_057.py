import unittest

from repo_ready.human_byte_size_codec_a23p1_d23m2_057 import (
    ByteSizeError,
    format_size,
    parse_size,
)


class TestParse(unittest.TestCase):
    def test_happy(self) -> None:
        self.assertEqual(parse_size("0"), 0)
        self.assertEqual(parse_size("512 B"), 512)
        self.assertEqual(parse_size("1KiB"), 1024)
        self.assertEqual(parse_size("1 MiB"), 1024**2)
        self.assertEqual(parse_size("2 GiB"), 2 * 1024**3)
        self.assertEqual(parse_size("1 KB"), 1000)
        self.assertEqual(parse_size("3 mb"), 3_000_000)
        self.assertEqual(parse_size(" 1 GB "), 10**9)

    def test_fractions_exact(self) -> None:
        self.assertEqual(parse_size("1.5 KiB"), 1536)
        self.assertEqual(parse_size("0.001 KB"), 1)
        self.assertEqual(parse_size("1.50 KB"), 1500)

    def test_huge_exact(self) -> None:
        self.assertEqual(parse_size("123456789012345678901 B"), 123456789012345678901)

    def test_errors(self) -> None:
        for bad in ["", " ", "KB", "-1 KB", "1.5 B", "0.0001 KB", "1 XB", "1 K",
                    "1..5 KB", "1,5 KB", "1  KB", "1 KB KB", ".5 KB", "1. KB", "1e3 B"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ByteSizeError):
                    parse_size(bad)
        with self.assertRaises(ByteSizeError):
            parse_size(5)  # type: ignore[arg-type]


class TestFormat(unittest.TestCase):
    def test_binary(self) -> None:
        self.assertEqual(format_size(0), "0 B")
        self.assertEqual(format_size(1023), "1023 B")
        self.assertEqual(format_size(1024), "1 KiB")
        self.assertEqual(format_size(1536), "1.5 KiB")
        self.assertEqual(format_size(1024**3), "1 GiB")
        self.assertEqual(format_size(1024**5), "1024 TiB")

    def test_decimal(self) -> None:
        self.assertEqual(format_size(999, binary=False), "999 B")
        self.assertEqual(format_size(1000, binary=False), "1 KB")
        self.assertEqual(format_size(1500, binary=False), "1.5 KB")
        self.assertEqual(format_size(2 * 10**9, binary=False), "2 GB")

    def test_rounding(self) -> None:
        self.assertEqual(format_size(1005, binary=False), "1.01 KB")
        self.assertEqual(format_size(1004, binary=False), "1 KB")
        self.assertEqual(format_size(1004, binary=False, precision=3), "1.004 KB")
        self.assertEqual(format_size(1500, binary=False, precision=0), "2 KB")

    def test_roundtrip(self) -> None:
        for n in (0, 1, 1024, 1536, 2 * 1024**2, 3 * 1024**4):
            self.assertEqual(parse_size(format_size(n)), n)

    def test_errors(self) -> None:
        for bad in (-1, 1.5, "1", True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ByteSizeError):
                    format_size(bad)  # type: ignore[arg-type]
        with self.assertRaises(ByteSizeError):
            format_size(1, precision=-1)
        with self.assertRaises(ByteSizeError):
            format_size(1, precision=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
