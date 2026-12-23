import itertools
import unittest
from fractions import Fraction

from repo_ready.color_hex_rgb_hsl_converter_a23p2 import (
    contrast_ratio,
    hex_to_hsl,
    hex_to_rgb,
    hsl_to_hex,
    hsl_to_rgb,
    relative_luminance,
    rgb_to_hex,
    rgb_to_hsl,
)

# (hex, rgb, hsl) triples that are exact in all three representations.
KNOWN_COLORS = (
    ("#000000", (0, 0, 0), (0.0, 0.0, 0.0)),
    ("#ffffff", (255, 255, 255), (0.0, 0.0, 100.0)),
    ("#ff0000", (255, 0, 0), (0.0, 100.0, 50.0)),
    ("#ffff00", (255, 255, 0), (60.0, 100.0, 50.0)),
    ("#00ff00", (0, 255, 0), (120.0, 100.0, 50.0)),
    ("#00ffff", (0, 255, 255), (180.0, 100.0, 50.0)),
    ("#0000ff", (0, 0, 255), (240.0, 100.0, 50.0)),
    ("#ff00ff", (255, 0, 255), (300.0, 100.0, 50.0)),
    ("#336699", (51, 102, 153), (210.0, 50.0, 40.0)),
)

INVALID_HEX = (
    "",
    "#",
    "fff",
    "#ff",
    "#ffff",
    "#fffff",
    "#fffffff",
    "#ffffffff",
    "#ggg",
    "#12345z",
    " #fff",
    "#fff\n",
    "#+1+1+1",
    "#\uff11\uff12\uff13",
    None,
    0xFFF,
    b"#fff",
)

INVALID_RGB = (
    (),
    (0, 0),
    (0, 0, 0, 0),
    (-1, 0, 0),
    (0, 256, 0),
    (0, 0, 1.0),
    (True, 0, 0),
    ("0", 0, 0),
    None,
    123,
)


class TestHex(unittest.TestCase):
    def test_parses_long_and_short_forms_in_any_case(self) -> None:
        expected = {
            "#336699": (51, 102, 153),
            "#369": (51, 102, 153),
            "#AbCdEf": (171, 205, 239),
            "#FfF": (255, 255, 255),
            "#010203": (1, 2, 3),
        }
        for value, rgb in expected.items():
            with self.subTest(value=value):
                self.assertEqual(hex_to_rgb(value), rgb)

    def test_formats_lowercase_zero_padded(self) -> None:
        self.assertEqual(rgb_to_hex((1, 10, 255)), "#010aff")
        self.assertEqual(rgb_to_hex([171, 205, 239]), "#abcdef")

    def test_rejects_invalid_hex(self) -> None:
        for value in INVALID_HEX:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    hex_to_rgb(value)

    def test_rejects_invalid_rgb(self) -> None:
        for function in (rgb_to_hex, rgb_to_hsl, relative_luminance):
            for rgb in INVALID_RGB:
                with self.subTest(function=function.__name__, rgb=rgb):
                    with self.assertRaises(ValueError):
                        function(rgb)


class TestHsl(unittest.TestCase):
    def test_known_colors(self) -> None:
        for value, rgb, hsl in KNOWN_COLORS:
            with self.subTest(value=value):
                self.assertEqual(rgb_to_hsl(rgb), hsl)
                self.assertEqual(hex_to_hsl(value), hsl)
                self.assertEqual(hsl_to_rgb(hsl), rgb)
                self.assertEqual(hsl_to_hex(hsl), value)

    def test_results_are_unrounded(self) -> None:
        hue, saturation, lightness = rgb_to_hsl((255, 128, 0))
        self.assertEqual(hue, float(Fraction(128 * 60, 255)))
        self.assertEqual(saturation, 100.0)
        self.assertEqual(lightness, 50.0)

    def test_red_sector_below_zero_wraps(self) -> None:
        hue = rgb_to_hsl((255, 0, 1))[0]
        self.assertTrue(359.0 < hue < 360.0)

    def test_halfway_channels_round_up(self) -> None:
        self.assertEqual(hsl_to_rgb((0, 0, 50)), (128, 128, 128))
        self.assertEqual(hsl_to_rgb((0, 100, 25)), (128, 0, 0))

    def test_hue_wraps(self) -> None:
        for hue in (120, 480, -240, 120.0, Fraction(120)):
            with self.subTest(hue=hue):
                self.assertEqual(hsl_to_rgb((hue, 100, 50)), (0, 255, 0))
        self.assertEqual(hsl_to_rgb((360, 100, 50)), (255, 0, 0))

    def test_round_trip_over_rgb_grid(self) -> None:
        levels = (0, 1, 2, 63, 127, 128, 129, 200, 253, 254, 255)
        for rgb in itertools.product(levels, repeat=3):
            self.assertEqual(hsl_to_rgb(rgb_to_hsl(rgb)), rgb)

    def test_rejects_invalid_hsl(self) -> None:
        invalid = (
            (0, -1, 50),
            (0, 101, 50),
            (0, 50, -0.1),
            (0, 50, 100.1),
            (float("nan"), 50, 50),
            (float("inf"), 50, 50),
            (0, float("nan"), 50),
            (True, 50, 50),
            ("0", 50, 50),
            (0, 50),
            (0, 50, 50, 1),
            None,
        )
        for hsl in invalid:
            with self.subTest(hsl=hsl):
                with self.assertRaises(ValueError):
                    hsl_to_rgb(hsl)


class TestContrast(unittest.TestCase):
    def test_luminance_of_black_white_and_primaries(self) -> None:
        expected = {
            "#000": 0.0,
            "#fff": 1.0,
            "#f00": 0.2126,
            "#0f0": 0.7152,
            "#00f": 0.0722,
        }
        for value, luminance in expected.items():
            with self.subTest(value=value):
                self.assertAlmostEqual(relative_luminance(value), luminance, places=12)

    def test_luminance_on_both_sides_of_linear_threshold(self) -> None:
        self.assertAlmostEqual(relative_luminance((10, 10, 10)), 10 / 255 / 12.92, places=15)
        self.assertAlmostEqual(
            relative_luminance((11, 11, 11)), ((11 / 255 + 0.055) / 1.055) ** 2.4, places=15
        )

    def test_black_on_white_is_21(self) -> None:
        self.assertAlmostEqual(contrast_ratio("#000", "#fff"), 21.0, places=12)

    def test_same_color_is_1(self) -> None:
        self.assertEqual(contrast_ratio("#336699", (51, 102, 153)), 1.0)

    def test_order_does_not_matter(self) -> None:
        self.assertEqual(contrast_ratio("#123", "#fed"), contrast_ratio("#fed", "#123"))

    def test_ratios_around_aa_threshold_are_not_rounded(self) -> None:
        passing = contrast_ratio("#767676", "#ffffff")
        failing = contrast_ratio("#777777", "#ffffff")
        self.assertAlmostEqual(passing, 4.542224959605253, places=12)
        self.assertAlmostEqual(failing, 4.478089453577214, places=12)
        self.assertGreaterEqual(passing, 4.5)
        self.assertLess(failing, 4.5)

    def test_rejects_invalid_colors(self) -> None:
        for first, second in (("fff", "#000"), ("#000", None), ((0, 0, 256), "#000")):
            with self.subTest(first=first, second=second):
                with self.assertRaises(ValueError):
                    contrast_ratio(first, second)


if __name__ == "__main__":
    unittest.main()
