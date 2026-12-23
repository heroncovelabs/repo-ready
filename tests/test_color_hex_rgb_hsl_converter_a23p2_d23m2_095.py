import unittest

from repo_ready import color_hex_rgb_hsl_converter_a23p2_d23m2_095 as m


class TestHex(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(m.hex_to_rgb("#fff"), (255, 255, 255))
        self.assertEqual(m.hex_to_rgb("#1A2b3C"), (26, 43, 60))
        self.assertEqual(m.hex_to_rgb("#a0f"), (170, 0, 255))

    def test_invalid(self) -> None:
        for bad in ["", "fff", "#ff", "#ffff", "#fffff", "#fffffff", "#ggg", "#fff\n", " #fff", "#ﬀf", None, 5]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                m.hex_to_rgb(bad)  # type: ignore[arg-type]

    def test_format(self) -> None:
        self.assertEqual(m.rgb_to_hex((0, 15, 255)), "#000fff")

    def test_rgb_invalid(self) -> None:
        for bad in [(256, 0, 0), (-1, 0, 0), (0, 0), (1.0, 0, 0), (True, 0, 0), "abc", None]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                m.rgb_to_hex(bad)  # type: ignore[arg-type]


class TestHsl(unittest.TestCase):
    def test_rgb_to_hsl(self) -> None:
        self.assertEqual(m.rgb_to_hsl((255, 0, 0)), (0.0, 100.0, 50.0))
        self.assertEqual(m.rgb_to_hsl((0, 255, 0)), (120.0, 100.0, 50.0))
        self.assertEqual(m.rgb_to_hsl((0, 0, 255)), (240.0, 100.0, 50.0))
        self.assertEqual(m.rgb_to_hsl((0, 0, 0)), (0.0, 0.0, 0.0))
        self.assertEqual(m.rgb_to_hsl((255, 255, 255)), (0.0, 0.0, 100.0))
        self.assertEqual(m.rgb_to_hsl((128, 128, 128)), (0.0, 0.0, 50.2))
        self.assertEqual(m.rgb_to_hsl((255, 0, 128)), (329.88, 100.0, 50.0))

    def test_hsl_to_rgb(self) -> None:
        self.assertEqual(m.hsl_to_rgb((0, 100, 50)), (255, 0, 0))
        self.assertEqual(m.hsl_to_rgb((360, 100, 50)), (255, 0, 0))
        self.assertEqual(m.hsl_to_rgb((60, 100, 50)), (255, 255, 0))
        self.assertEqual(m.hsl_to_rgb((180, 100, 50)), (0, 255, 255))
        self.assertEqual(m.hsl_to_rgb((300, 100, 50)), (255, 0, 255))
        self.assertEqual(m.hsl_to_rgb((200, 0, 100)), (255, 255, 255))
        self.assertEqual(m.hsl_to_rgb((200, 50, 0)), (0, 0, 0))

    def test_round_trip(self) -> None:
        for rgb in [(12, 200, 99), (255, 128, 0), (1, 2, 3), (250, 250, 251), (77, 77, 78)]:
            self.assertEqual(m.hsl_to_rgb(m.rgb_to_hsl(rgb)), rgb)

    def test_hex_helpers(self) -> None:
        self.assertEqual(m.hex_to_hsl("#f00"), (0.0, 100.0, 50.0))
        self.assertEqual(m.hsl_to_hex((240, 100, 50)), "#0000ff")

    def test_invalid(self) -> None:
        for bad in [(361, 0, 0), (-1, 0, 0), (0, 101, 0), (0, 0, -1), (0, 0), (float("nan"), 0, 0),
                    ("1", 0, 0), (True, 0, 0), None]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                m.hsl_to_rgb(bad)  # type: ignore[arg-type]


class TestContrast(unittest.TestCase):
    def test_extremes(self) -> None:
        self.assertAlmostEqual(m.contrast_ratio((0, 0, 0), (255, 255, 255)), 21.0, places=9)
        self.assertEqual(m.contrast_ratio((9, 9, 9), (9, 9, 9)), 1.0)

    def test_order_independent(self) -> None:
        a, b = (10, 100, 200), (240, 240, 10)
        self.assertEqual(m.contrast_ratio(a, b), m.contrast_ratio(b, a))

    def test_known(self) -> None:
        # #777 on white is the well-known ~4.48 ratio
        self.assertEqual(round(m.contrast_ratio_hex("#777777", "#fff"), 2), 4.48)
        self.assertEqual(round(m.contrast_ratio_hex("#767676", "#ffffff"), 2), 4.54)

    def test_luminance(self) -> None:
        self.assertEqual(m.relative_luminance((0, 0, 0)), 0.0)
        self.assertAlmostEqual(m.relative_luminance((255, 255, 255)), 1.0, places=12)
        self.assertAlmostEqual(m.relative_luminance((255, 0, 0)), 0.2126, places=12)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            m.contrast_ratio((0, 0, 300), (0, 0, 0))
        with self.assertRaises(ValueError):
            m.contrast_ratio_hex("nope", "#fff")


if __name__ == "__main__":
    unittest.main()
