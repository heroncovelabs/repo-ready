import math
import unittest

from repo_ready.color_hex_rgb_hsl_converter_n23p1 import (
    contrast_ratio,
    hex_to_hsl,
    hex_to_rgb,
    hsl_to_hex,
    hsl_to_rgb,
    relative_luminance,
    rgb_to_hex,
    rgb_to_hsl,
)

# (hex, rgb, hsl) reference triples with exact HSL values.
REFERENCE = [
    ("#000000", (0, 0, 0), (0.0, 0.0, 0.0)),
    ("#ffffff", (255, 255, 255), (0.0, 0.0, 100.0)),
    ("#ff0000", (255, 0, 0), (0.0, 100.0, 50.0)),
    ("#00ff00", (0, 255, 0), (120.0, 100.0, 50.0)),
    ("#0000ff", (0, 0, 255), (240.0, 100.0, 50.0)),
    ("#ffff00", (255, 255, 0), (60.0, 100.0, 50.0)),
    ("#00ffff", (0, 255, 255), (180.0, 100.0, 50.0)),
    ("#ff00ff", (255, 0, 255), (300.0, 100.0, 50.0)),
]


class TestHexToRgb(unittest.TestCase):
    def test_six_digit(self) -> None:
        self.assertEqual(hex_to_rgb("#1a2b3c"), (26, 43, 60))

    def test_three_digit_expands(self) -> None:
        self.assertEqual(hex_to_rgb("#abc"), (170, 187, 204))
        self.assertEqual(hex_to_rgb("#fff"), (255, 255, 255))

    def test_case_insensitive(self) -> None:
        self.assertEqual(hex_to_rgb("#AbCdEf"), hex_to_rgb("#abcdef"))

    def test_invalid_values(self) -> None:
        for text in ["", "#", "fff", "#ff", "#ffff", "#fffff", "#fffffff",
                     "#ggg", " #fff", "#fff ", "#fff\n", "##fff", "0xffffff"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    hex_to_rgb(text)

    def test_invalid_type(self) -> None:
        for value in [None, 0xFFFFFF, b"#fff", (255, 255, 255)]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    hex_to_rgb(value)  # type: ignore[arg-type]


class TestRgbToHex(unittest.TestCase):
    def test_lowercase_padded(self) -> None:
        self.assertEqual(rgb_to_hex((10, 171, 0)), "#0aab00")

    def test_reference_round_trip(self) -> None:
        for text, rgb, _ in REFERENCE:
            with self.subTest(text=text):
                self.assertEqual(rgb_to_hex(rgb), text)
                self.assertEqual(hex_to_rgb(text), rgb)

    def test_out_of_range(self) -> None:
        for rgb in [(-1, 0, 0), (0, 256, 0), (0, 0, 1000)]:
            with self.subTest(rgb=rgb):
                with self.assertRaises(ValueError):
                    rgb_to_hex(rgb)

    def test_wrong_length(self) -> None:
        for rgb in [(), (1, 2), (1, 2, 3, 4)]:
            with self.subTest(rgb=rgb):
                with self.assertRaises(ValueError):
                    rgb_to_hex(rgb)  # type: ignore[arg-type]

    def test_wrong_types(self) -> None:
        for rgb in [[1, 2, 3], "#fff", None, (1.0, 2, 3), (True, 0, 0), (1, "2", 3)]:
            with self.subTest(rgb=rgb):
                with self.assertRaises(TypeError):
                    rgb_to_hex(rgb)  # type: ignore[arg-type]


class TestRgbToHsl(unittest.TestCase):
    def test_reference_colors(self) -> None:
        for text, rgb, hsl in REFERENCE:
            with self.subTest(text=text):
                self.assertEqual(rgb_to_hsl(rgb), hsl)

    def test_grey_is_achromatic(self) -> None:
        h, s, l = rgb_to_hsl((128, 128, 128))
        self.assertEqual((h, s), (0.0, 0.0))
        self.assertAlmostEqual(l, 50.19607843137255)

    def test_arbitrary_color(self) -> None:
        h, s, l = rgb_to_hsl((51, 102, 153))
        self.assertAlmostEqual(h, 210.0)
        self.assertAlmostEqual(s, 50.0)
        self.assertAlmostEqual(l, 40.0)

    def test_hue_wraps_below_360(self) -> None:
        h, _, _ = rgb_to_hsl((255, 0, 1))
        self.assertGreaterEqual(h, 0.0)
        self.assertLess(h, 360.0)
        self.assertAlmostEqual(h, 359.7647058823529)

    def test_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            rgb_to_hsl((0, 0, 256))
        with self.assertRaises(TypeError):
            rgb_to_hsl([0, 0, 0])  # type: ignore[arg-type]

    def test_hex_to_hsl(self) -> None:
        self.assertEqual(hex_to_hsl("#f00"), (0.0, 100.0, 50.0))


class TestHslToRgb(unittest.TestCase):
    def test_reference_colors(self) -> None:
        for text, rgb, hsl in REFERENCE:
            with self.subTest(text=text):
                self.assertEqual(hsl_to_rgb(hsl), rgb)
                self.assertEqual(hsl_to_hex(hsl), text)

    def test_arbitrary_color(self) -> None:
        self.assertEqual(hsl_to_rgb((210, 50, 40)), (51, 102, 153))

    def test_accepts_ints(self) -> None:
        self.assertEqual(hsl_to_rgb((0, 0, 100)), (255, 255, 255))

    def test_rounds_half_up(self) -> None:
        # 50% lightness grey is 127.5 before rounding.
        self.assertEqual(hsl_to_rgb((0.0, 0.0, 50.0)), (128, 128, 128))

    def test_hue_wraps(self) -> None:
        self.assertEqual(hsl_to_rgb((360.0, 100.0, 50.0)), (255, 0, 0))
        self.assertEqual(hsl_to_rgb((480.0, 100.0, 50.0)), (0, 255, 0))
        self.assertEqual(hsl_to_rgb((-120.0, 100.0, 50.0)), (0, 0, 255))
        self.assertEqual(hsl_to_rgb((-1e-20, 100.0, 50.0)), (255, 0, 0))

    def test_round_trip_all_grid_colors(self) -> None:
        for r in range(0, 256, 17):
            for g in range(0, 256, 51):
                for b in range(0, 256, 85):
                    with self.subTest(rgb=(r, g, b)):
                        self.assertEqual(hsl_to_rgb(rgb_to_hsl((r, g, b))), (r, g, b))

    def test_out_of_range(self) -> None:
        for hsl in [(0, -0.1, 50), (0, 100.1, 50), (0, 50, -1), (0, 50, 101)]:
            with self.subTest(hsl=hsl):
                with self.assertRaises(ValueError):
                    hsl_to_rgb(hsl)

    def test_non_finite(self) -> None:
        for hsl in [(math.nan, 50, 50), (math.inf, 50, 50), (0, math.nan, 50)]:
            with self.subTest(hsl=hsl):
                with self.assertRaises(ValueError):
                    hsl_to_rgb(hsl)

    def test_wrong_length(self) -> None:
        with self.assertRaises(ValueError):
            hsl_to_rgb((0, 0))  # type: ignore[arg-type]

    def test_wrong_types(self) -> None:
        for hsl in [[0, 0, 0], None, (0, "50", 50), (0, True, 50)]:
            with self.subTest(hsl=hsl):
                with self.assertRaises(TypeError):
                    hsl_to_rgb(hsl)  # type: ignore[arg-type]


class TestRelativeLuminance(unittest.TestCase):
    def test_extremes(self) -> None:
        self.assertEqual(relative_luminance("#000"), 0.0)
        self.assertAlmostEqual(relative_luminance("#fff"), 1.0, places=12)

    def test_primaries_use_wcag_coefficients(self) -> None:
        self.assertAlmostEqual(relative_luminance((255, 0, 0)), 0.2126)
        self.assertAlmostEqual(relative_luminance((0, 255, 0)), 0.7152)
        self.assertAlmostEqual(relative_luminance((0, 0, 255)), 0.0722)

    def test_linear_segment(self) -> None:
        # 10/255 is below the 0.04045 threshold, so it is divided by 12.92.
        expected = (10 / 255) / 12.92
        self.assertAlmostEqual(relative_luminance((10, 10, 10)), expected, places=15)

    def test_hex_and_tuple_agree(self) -> None:
        self.assertEqual(relative_luminance("#777777"), relative_luminance((119, 119, 119)))

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            relative_luminance("#12")
        with self.assertRaises(TypeError):
            relative_luminance(None)  # type: ignore[arg-type]


class TestContrastRatio(unittest.TestCase):
    def test_black_white(self) -> None:
        self.assertAlmostEqual(contrast_ratio("#000", "#fff"), 21.0, places=12)

    def test_same_color_is_one(self) -> None:
        self.assertEqual(contrast_ratio("#336699", (51, 102, 153)), 1.0)

    def test_order_independent(self) -> None:
        self.assertEqual(
            contrast_ratio("#777777", "#ffffff"), contrast_ratio("#ffffff", "#777777")
        )

    def test_known_values(self) -> None:
        # #777 on white sits just below the 4.5:1 AA threshold.
        self.assertAlmostEqual(contrast_ratio("#777", "#fff"), 4.478089453577214)
        self.assertAlmostEqual(contrast_ratio("#767676", "#fff"), 4.542224959605253)

    def test_deterministic(self) -> None:
        self.assertEqual(
            contrast_ratio("#1a2b3c", "#fedcba"), contrast_ratio("#1a2b3c", "#fedcba")
        )

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            contrast_ratio("#fff", "white")
        with self.assertRaises(ValueError):
            contrast_ratio((0, 0, 300), "#fff")
        with self.assertRaises(TypeError):
            contrast_ratio("#fff", [0, 0, 0])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
