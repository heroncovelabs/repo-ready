import unittest

from repo_ready.human_byte_size_codec_c23p1 import format_size, parse_size


class TestParse(unittest.TestCase):
    def test_happy(self) -> None:
        cases = {
            "0": 0,
            "5": 5,
            "5 B": 5,
            "1KiB": 1024,
            "1 MiB": 1024**2,
            "2 GiB": 2 * 1024**3,
            "1 KB": 1000,
            "3 MB": 3_000_000,
            "1 GB": 10**9,
            "1 TB": 10**12,
            "1 TiB": 1024**4,
            "1.5 KiB": 1536,
            "0.5 KB": 500,
            "1.000 KB": 1000,
            "  7 kib ": 7168,
            "1 gb": 10**9,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_size(text), expected)

    def test_exact_large(self) -> None:
        self.assertEqual(parse_size("123456789012345678901234567890 B"), 123456789012345678901234567890)

    def test_errors(self) -> None:
        for bad in ["", " ", "KiB", "-1 B", "+1 B", "1.5.0 KB", "1. KB", ".5 KB",
                    "1 XB", "1 K", "1 KiB extra", "1,5 KB", "0.3 B", "1.0001 KB",
                    "١ B", "1e3 B"]:
            with self.subTest(text=bad):
                with self.assertRaises(ValueError):
                    parse_size(bad)

    def test_type_error(self) -> None:
        for bad in [None, 5, 1.5, b"1 B"]:
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    parse_size(bad)  # type: ignore[arg-type]


class TestFormat(unittest.TestCase):
    def test_binary(self) -> None:
        cases = {
            0: "0 B",
            1023: "1023 B",
            1024: "1 KiB",
            1536: "1.5 KiB",
            1025: "1.0009765625 KiB",
            1024**2: "1 MiB",
            3 * 1024**3 + 512 * 1024**2: "3.5 GiB",
            1024**4: "1 TiB",
            1024**5: "1024 TiB",
        }
        for n, expected in cases.items():
            with self.subTest(n=n):
                self.assertEqual(format_size(n), expected)

    def test_decimal(self) -> None:
        cases = {
            999: "999 B",
            1000: "1 KB",
            1500: "1.5 KB",
            1001: "1.001 KB",
            1050: "1.05 KB",
            2_000_000: "2 MB",
            10**9: "1 GB",
            10**12: "1 TB",
        }
        for n, expected in cases.items():
            with self.subTest(n=n):
                self.assertEqual(format_size(n, binary=False), expected)

    def test_round_trip(self) -> None:
        for n in [0, 1, 999, 1000, 1023, 1024, 1025, 123456789, 10**15 + 7, 2**70 + 1]:
            for binary in (True, False):
                with self.subTest(n=n, binary=binary):
                    self.assertEqual(parse_size(format_size(n, binary=binary)), n)

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            format_size(-1)
        for bad in [1.5, "1", None, True]:
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    format_size(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
