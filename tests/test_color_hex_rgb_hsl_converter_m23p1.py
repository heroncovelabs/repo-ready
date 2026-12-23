import unittest

from repo_ready import color_hex_rgb_hsl_converter_m23p1 as m


class TestHex(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(m.hex_to_rgb("#fff"), (255, 255, 255))
        self.assertEqual(m.hex_to_rgb("#1A2b3C"), (26, 43, 60))
        self.assertEqual(m.hex_to_rgb("#0af"), (0, 170, 255))

    def test_parse_invalid(self) -> None:
        for bad in ["", "fff", "#ff", "#ffff", "#ggg", "#1234567", "#fff\n", " #fff", None, 5]:
            with self.assertRaises(m.ColorError):
                m.hex_to_rgb(bad)  # type: ignore[arg-type]

    def test_format(self) -> None:
        self.assertEqual(m.rgb_to_hex((0, 10, 255)), "#000aff")

    def test_format_invalid(self) -> None:
        for bad in [(256, 0, 0), (-1, 0, 0), (1, 2), (1.0, 2, 3), (True, 0, 0), "abc", None]:
            with self.assertRaises(m.ColorError):
                m.rgb_to_hex(bad)  # type: ignore[arg-type]


class TestHsl(unittest.TestCase):
    def test_primaries(self) -> None:
        self.assertEqual(m.rgb_to_hsl((255, 0, 0)), (0.0, 100.0, 50.0))
        self.assertEqual(m.rgb_to_hsl((0, 255, 0))[0], 120.0)
        self.assertEqual(m.rgb_to_hsl((0, 0, 255))[0], 240.0)
        self.assertEqual(m.rgb_to_hsl((0, 0, 0)), (0.0, 0.0, 0.0))
        self.assertEqual(m.rgb_to_hsl((255, 255, 255)), (0.0, 0.0, 100.0))

    def test_magenta_wraps(self) -> None:
        self.assertAlmostEqual(m.rgb_to_hsl((255, 0, 128))[0], 329.8823529412, places=6)

    def test_to_rgb(self) -> None:
        self.assertEqual(m.hsl_to_rgb((0, 100, 50)), (255, 0, 0))
        self.assertEqual(m.hsl_to_rgb((360, 100, 50)), (255, 0, 0))
        self.assertEqual(m.hsl_to_rgb((120, 100, 50)), (0, 255, 0))
        self.assertEqual(m.hsl_to_rgb((240, 100, 50)), (0, 0, 255))
        self.assertEqual(m.hsl_to_rgb((60, 100, 50)), (255, 255, 0))
        self.assertEqual(m.hsl_to_rgb((180, 100, 50)), (0, 255, 255))
        self.assertEqual(m.hsl_to_rgb((300, 100, 50)), (255, 0, 255))
        self.assertEqual(m.hsl_to_rgb((200, 0, 100)), (255, 255, 255))
        self.assertEqual(m.hsl_to_rgb((200, 50, 0)), (0, 0, 0))

    def test_roundtrip_all_grid(self) -> None:
        for r in range(0, 256, 15):
            for g in range(0, 256, 17):
                for b in range(0, 256, 51):
                    self.assertEqual(m.hsl_to_rgb(m.rgb_to_hsl((r, g, b))), (r, g, b))

    def test_invalid(self) -> None:
        for bad in [(361, 0, 0), (-1, 0, 0), (0, 101, 0), (0, 0, -0.1),
                    (0, 0), ("0", 0, 0), (float("nan"), 0, 0), (True, 0, 0), None]:
            with self.assertRaises(m.ColorError):
                m.hsl_to_rgb(bad)  # type: ignore[arg-type]

    def test_hex_helpers(self) -> None:
        self.assertEqual(m.hex_to_hsl("#f00"), (0.0, 100.0, 50.0))
        self.assertEqual(m.hsl_to_hex((240, 100, 50)), "#0000ff")


class TestContrast(unittest.TestCase):
    def test_luminance(self) -> None:
        self.assertEqual(m.relative_luminance((0, 0, 0)), 0.0)
        self.assertAlmostEqual(m.relative_luminance((255, 255, 255)), 1.0, places=12)

    def test_black_white(self) -> None:
        self.assertAlmostEqual(m.contrast_ratio((0, 0, 0), (255, 255, 255)), 21.0, places=9)
        self.assertAlmostEqual(m.contrast_ratio((255, 255, 255), (0, 0, 0)), 21.0, places=9)

    def test_same(self) -> None:
        self.assertEqual(m.contrast_ratio((10, 20, 30), (10, 20, 30)), 1.0)

    def test_known(self) -> None:
        # #777 on white is the classic ~4.48:1 case.
        self.assertEqual(round(m.contrast_ratio_hex("#777777", "#ffffff"), 2), 4.48)
        self.assertEqual(round(m.contrast_ratio_hex("#767676", "#fff"), 2), 4.54)

    def test_invalid(self) -> None:
        with self.assertRaises(m.ColorError):
            m.contrast_ratio((0, 0, 256), (0, 0, 0))
        with self.assertRaises(m.ColorError):
            m.contrast_ratio_hex("#zzz", "#fff")

    def test_levels(self) -> None:
        self.assertEqual(m.wcag_levels(21.0), (True, True))
        self.assertEqual(m.wcag_levels(4.5), (True, False))
        self.assertEqual(m.wcag_levels(4.49), (False, False))
        self.assertEqual(m.wcag_levels(3.0, large_text=True), (True, False))
        self.assertEqual(m.wcag_levels(4.5, large_text=True), (True, True))
        self.assertEqual(m.wcag_levels(2.9, large_text=True), (False, False))
        with self.assertRaises(m.ColorError):
            m.wcag_levels("x")  # type: ignore[arg-type]
        with self.assertRaises(m.ColorError):
            m.wcag_levels(float("nan"))


if __name__ == "__main__":
    unittest.main()
