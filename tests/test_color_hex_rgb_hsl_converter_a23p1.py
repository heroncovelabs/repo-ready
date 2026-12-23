import unittest

from repo_ready.color_hex_rgb_hsl_converter_a23p1 import (
    contrast_ratio,
    format_hex,
    hsl_to_rgb,
    parse_hex,
    relative_luminance,
    rgb_to_hsl,
    to_rgb,
    validate_rgb,
)


class TestParseHex(unittest.TestCase):
    def test_long_form(self) -> None:
        self.assertEqual(parse_hex("#000000"), (0, 0, 0))
        self.assertEqual(parse_hex("#ffffff"), (255, 255, 255))
        self.assertEqual(parse_hex("#1a2B3c"), (26, 43, 60))

    def test_short_form_expands_each_digit(self) -> None:
        self.assertEqual(parse_hex("#fff"), (255, 255, 255))
        self.assertEqual(parse_hex("#ABC"), (170, 187, 204))
        self.assertEqual(parse_hex("#f00"), (255, 0, 0))

    def test_malformed_raises_value_error(self) -> None:
        for bad in ("", "#", "fff", "#ff", "#ffff", "#fffff", "#fffffff", " #fff", "#ggg", "#12345z", "##fff"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_hex(bad)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_hex(0xFFFFFF)  # type: ignore[arg-type]


class TestValidateRgb(unittest.TestCase):
    def test_valid_tuple_and_list(self) -> None:
        self.assertEqual(validate_rgb((0, 128, 255)), (0, 128, 255))
        self.assertEqual(validate_rgb([1, 2, 3]), (1, 2, 3))

    def test_channel_boundaries(self) -> None:
        self.assertEqual(validate_rgb((0, 0, 0)), (0, 0, 0))
        self.assertEqual(validate_rgb((255, 255, 255)), (255, 255, 255))
        for bad in ((-1, 0, 0), (0, 256, 0), (0, 0, 1000)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_rgb(bad)

    def test_rejects_bools_floats_and_wrong_length(self) -> None:
        for bad in ((True, 0, 0), (1.0, 0, 0), (0, None, 0), (), (1, 2), (1, 2, 3, 4)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_rgb(bad)

    def test_rejects_wrong_container_type(self) -> None:
        with self.assertRaises(TypeError):
            validate_rgb(5)
        with self.assertRaises(TypeError):
            validate_rgb("#ffffff")

    def test_to_rgb_dispatches(self) -> None:
        self.assertEqual(to_rgb("#0f0"), (0, 255, 0))
        self.assertEqual(to_rgb((0, 255, 0)), (0, 255, 0))


class TestFormatHex(unittest.TestCase):
    def test_lowercase_long_form(self) -> None:
        self.assertEqual(format_hex("#ABC"), "#aabbcc")
        self.assertEqual(format_hex((255, 0, 16)), "#ff0010")
        self.assertEqual(format_hex((0, 0, 0)), "#000000")

    def test_round_trip(self) -> None:
        self.assertEqual(format_hex(parse_hex("#0a0b0c")), "#0a0b0c")

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            format_hex((256, 0, 0))


class TestRgbToHsl(unittest.TestCase):
    def test_primaries(self) -> None:
        self.assertEqual(rgb_to_hsl("#ff0000"), (0.0, 100.0, 50.0))
        self.assertEqual(rgb_to_hsl((0, 255, 0)), (120.0, 100.0, 50.0))
        self.assertEqual(rgb_to_hsl((0, 0, 255)), (240.0, 100.0, 50.0))

    def test_red_with_blue_wraps_hue(self) -> None:
        h, s, l = rgb_to_hsl((255, 0, 128))
        self.assertAlmostEqual(h, 360 - 60 * 128 / 255)
        self.assertAlmostEqual(s, 100.0)
        self.assertAlmostEqual(l, 50.0)

    def test_greys_have_zero_hue_and_saturation(self) -> None:
        self.assertEqual(rgb_to_hsl((0, 0, 0)), (0.0, 0.0, 0.0))
        self.assertEqual(rgb_to_hsl((255, 255, 255)), (0.0, 0.0, 100.0))
        h, s, l = rgb_to_hsl("#808080")
        self.assertEqual((h, s), (0.0, 0.0))
        self.assertAlmostEqual(l, 128 / 255 * 100)

    def test_mixed_colour(self) -> None:
        h, s, l = rgb_to_hsl("#3366cc")
        self.assertAlmostEqual(h, 220.0)
        self.assertAlmostEqual(s, 60.0)
        self.assertAlmostEqual(l, 50.0)

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            rgb_to_hsl("#12")


class TestHslToRgb(unittest.TestCase):
    def test_primaries_and_secondaries(self) -> None:
        self.assertEqual(hsl_to_rgb(0, 100, 50), (255, 0, 0))
        self.assertEqual(hsl_to_rgb(60, 100, 50), (255, 255, 0))
        self.assertEqual(hsl_to_rgb(120, 100, 50), (0, 255, 0))
        self.assertEqual(hsl_to_rgb(180, 100, 50), (0, 255, 255))
        self.assertEqual(hsl_to_rgb(240, 100, 50), (0, 0, 255))
        self.assertEqual(hsl_to_rgb(300, 100, 50), (255, 0, 255))

    def test_greys(self) -> None:
        self.assertEqual(hsl_to_rgb(0, 0, 0), (0, 0, 0))
        self.assertEqual(hsl_to_rgb(200, 0, 100), (255, 255, 255))
        self.assertEqual(hsl_to_rgb(0, 0, 50), (128, 128, 128))

    def test_hue_boundary_just_below_360(self) -> None:
        self.assertEqual(hsl_to_rgb(359.99, 100, 50), (255, 0, 0))
        self.assertEqual(hsl_to_rgb(330, 100, 50), (255, 0, 128))

    def test_round_trip_through_hsl(self) -> None:
        for colour in ("#3366cc", "#123456", "#fedcba", "#808080"):
            with self.subTest(colour=colour):
                self.assertEqual(format_hex(hsl_to_rgb(*rgb_to_hsl(colour))), colour)

    def test_out_of_range_raises(self) -> None:
        for args in ((360, 50, 50), (-1, 50, 50), (0, 101, 50), (0, -1, 50), (0, 50, 100.5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                hsl_to_rgb(*args)

    def test_non_numeric_and_non_finite_raise(self) -> None:
        for args in ((True, 50, 50), ("0", 50, 50), (0, None, 50), (float("nan"), 50, 50), (0, 50, float("inf"))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                hsl_to_rgb(*args)


class TestContrastRatio(unittest.TestCase):
    def test_black_on_white_is_21(self) -> None:
        self.assertAlmostEqual(contrast_ratio("#000", "#fff"), 21.0, places=9)
        self.assertAlmostEqual(contrast_ratio((255, 255, 255), (0, 0, 0)), 21.0, places=9)

    def test_identical_colours_are_1(self) -> None:
        self.assertAlmostEqual(contrast_ratio("#336699", "#336699"), 1.0, places=12)

    def test_symmetric(self) -> None:
        self.assertEqual(contrast_ratio("#767676", "#ffffff"), contrast_ratio("#ffffff", "#767676"))

    def test_known_wcag_value(self) -> None:
        # #767676 on white is the classic 4.54:1 AA-boundary example.
        self.assertAlmostEqual(contrast_ratio("#767676", "#ffffff"), 4.54, places=2)

    def test_relative_luminance_endpoints(self) -> None:
        self.assertEqual(relative_luminance("#000000"), 0.0)
        self.assertAlmostEqual(relative_luminance("#ffffff"), 1.0, places=12)
        self.assertAlmostEqual(relative_luminance("#ff0000"), 0.2126, places=4)

    def test_linear_segment_boundary(self) -> None:
        # channel 10 is in the linear segment: 10/255 / 12.92
        self.assertAlmostEqual(relative_luminance((10, 10, 10)), (10 / 255) / 12.92, places=12)

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            contrast_ratio("#fff", "red")
        with self.assertRaises(ValueError):
            contrast_ratio((0, 0, 0), (0, 0, 300))


if __name__ == "__main__":
    unittest.main()
