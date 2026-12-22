import unittest

from repo_ready.color_hex_rgb_hsl_converter import (
    ColorError, contrast_ratio, hex_to_hsl, hex_to_rgb, hsl_to_hex,
    hsl_to_rgb, relative_luminance, rgb_to_hex, rgb_to_hsl,
)


class TestHex(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(hex_to_rgb("#fff"), (255, 255, 255))
        self.assertEqual(hex_to_rgb("#1A2b3C"), (26, 43, 60))
        self.assertEqual(hex_to_rgb("#abc"), (170, 187, 204))

    def test_invalid(self) -> None:
        for bad in ["", "fff", "#ff", "#ffff", "#fffff", "#ggg", "#1234567",
                    " #fff", "#fff\n", "#+12", None, 5]:
            with self.assertRaises(ColorError):
                hex_to_rgb(bad)  # type: ignore[arg-type]

    def test_format(self) -> None:
        self.assertEqual(rgb_to_hex((0, 10, 255)), "#000aff")
        self.assertEqual(rgb_to_hex([1, 2, 3]), "#010203")  # type: ignore[arg-type]

    def test_format_invalid(self) -> None:
        for bad in [(256, 0, 0), (-1, 0, 0), (1, 2), (1.0, 2, 3),
                    (True, 0, 0), "abc", None]:
            with self.assertRaises(ColorError):
                rgb_to_hex(bad)  # type: ignore[arg-type]


class TestHsl(unittest.TestCase):
    def test_rgb_to_hsl(self) -> None:
        self.assertEqual(rgb_to_hsl((255, 0, 0)), (0.0, 100.0, 50.0))
        self.assertEqual(rgb_to_hsl((0, 255, 0)), (120.0, 100.0, 50.0))
        self.assertEqual(rgb_to_hsl((0, 0, 255)), (240.0, 100.0, 50.0))
        self.assertEqual(rgb_to_hsl((0, 0, 0)), (0.0, 0.0, 0.0))
        self.assertEqual(rgb_to_hsl((255, 255, 255)), (0.0, 0.0, 100.0))
        self.assertEqual(rgb_to_hsl((128, 128, 128)), (0.0, 0.0, 50.2))
        self.assertEqual(rgb_to_hsl((255, 0, 1))[0], 359.76)

    def test_hsl_to_rgb(self) -> None:
        self.assertEqual(hsl_to_rgb((0, 100, 50)), (255, 0, 0))
        self.assertEqual(hsl_to_rgb((360, 100, 50)), (255, 0, 0))
        self.assertEqual(hsl_to_rgb((60, 100, 50)), (255, 255, 0))
        self.assertEqual(hsl_to_rgb((180, 100, 50)), (0, 255, 255))
        self.assertEqual(hsl_to_rgb((300, 100, 50)), (255, 0, 255))
        self.assertEqual(hsl_to_rgb((200, 0, 100)), (255, 255, 255))
        self.assertEqual(hsl_to_rgb((200, 50, 0)), (0, 0, 0))

    def test_roundtrip_all_gray_and_samples(self) -> None:
        for g in range(256):
            self.assertEqual(hsl_to_rgb(rgb_to_hsl((g, g, g))), (g, g, g))
        for rgb in [(26, 43, 60), (200, 100, 50), (1, 2, 3), (250, 128, 114)]:
            back = hsl_to_rgb(rgb_to_hsl(rgb))
            for a, b in zip(rgb, back):
                self.assertLessEqual(abs(a - b), 1)

    def test_hex_helpers(self) -> None:
        self.assertEqual(hex_to_hsl("#f00"), (0.0, 100.0, 50.0))
        self.assertEqual(hsl_to_hex((240, 100, 50)), "#0000ff")

    def test_invalid_hsl(self) -> None:
        for bad in [(361, 0, 0), (-1, 0, 0), (0, 101, 0), (0, 0, -1),
                    (0, 0), (float("nan"), 0, 0), (float("inf"), 0, 0),
                    ("1", 0, 0), (True, 0, 0), None]:
            with self.assertRaises(ColorError):
                hsl_to_rgb(bad)  # type: ignore[arg-type]

    def test_invalid_rgb_to_hsl(self) -> None:
        with self.assertRaises(ColorError):
            rgb_to_hsl((0, 0, 300))


class TestContrast(unittest.TestCase):
    def test_luminance(self) -> None:
        self.assertEqual(relative_luminance((0, 0, 0)), 0.0)
        self.assertAlmostEqual(relative_luminance((255, 255, 255)), 1.0, places=12)
        self.assertAlmostEqual(relative_luminance((255, 0, 0)), 0.2126, places=12)

    def test_ratio(self) -> None:
        self.assertAlmostEqual(contrast_ratio((0, 0, 0), (255, 255, 255)), 21.0, places=9)
        self.assertEqual(contrast_ratio((10, 20, 30), (10, 20, 30)), 1.0)
        self.assertAlmostEqual(contrast_ratio((119, 119, 119), (255, 255, 255)), 4.48, places=2)
        self.assertEqual(contrast_ratio((1, 2, 3), (200, 100, 50)),
                         contrast_ratio((200, 100, 50), (1, 2, 3)))

    def test_ratio_invalid(self) -> None:
        with self.assertRaises(ColorError):
            contrast_ratio((0, 0, 0), (0, 0, 256))


if __name__ == "__main__":
    unittest.main()
