import unittest
from decimal import Decimal

from repo_ready.metric_unit_dimensional_conv_a23p2_d23m2_094 import (
    UnitConversionError,
    convert,
    dimension_of,
)


class TestConvert(unittest.TestCase):
    def test_length(self) -> None:
        self.assertEqual(convert("1", "km", "m"), Decimal("1000"))
        self.assertEqual(convert(1, "mi", "ft"), Decimal("5280"))
        self.assertEqual(convert(Decimal("2.54"), "cm", "in"), Decimal("1"))
        self.assertEqual(convert(3, "ft", "yd"), Decimal("1"))

    def test_mass(self) -> None:
        self.assertEqual(convert(1, "lb", "oz"), Decimal("16"))
        self.assertEqual(convert(1, "kg", "g"), Decimal("1000"))
        self.assertEqual(convert(500, "mg", "g"), Decimal("0.5"))

    def test_temperature(self) -> None:
        self.assertEqual(convert(0, "C", "K"), Decimal("273.15"))
        self.assertEqual(convert(100, "C", "F"), Decimal("212"))
        self.assertEqual(convert(32, "F", "C"), Decimal("0"))
        self.assertEqual(convert(0, "K", "K"), Decimal("0"))
        self.assertEqual(convert(-40, "C", "F"), Decimal("-40"))

    def test_identity_and_zero(self) -> None:
        self.assertEqual(convert("0", "m", "km"), Decimal("0"))
        self.assertEqual(convert("7.5", "g", "g"), Decimal("7.5"))

    def test_deterministic(self) -> None:
        self.assertEqual(convert(1, "F", "C"), convert(1, "F", "C"))

    def test_dimension_of(self) -> None:
        self.assertEqual(dimension_of("m"), "length")
        self.assertEqual(dimension_of("kg"), "mass")
        self.assertEqual(dimension_of("K"), "temperature")

    def test_incompatible(self) -> None:
        for a, b in (("m", "kg"), ("kg", "C"), ("F", "ft")):
            with self.assertRaises(UnitConversionError):
                convert(1, a, b)

    def test_unknown_unit(self) -> None:
        with self.assertRaises(UnitConversionError):
            convert(1, "parsec", "m")
        with self.assertRaises(UnitConversionError):
            convert(1, "m", "")
        with self.assertRaises(UnitConversionError):
            dimension_of(None)  # type: ignore[arg-type]

    def test_bad_values(self) -> None:
        for bad in ("abc", "", "NaN", "Infinity", Decimal("NaN"), 1.5, True, None):
            with self.assertRaises(UnitConversionError):
                convert(bad, "m", "km")  # type: ignore[arg-type]

    def test_below_absolute_zero(self) -> None:
        with self.assertRaises(UnitConversionError):
            convert(-300, "C", "K")
        with self.assertRaises(UnitConversionError):
            convert(-1, "K", "C")


if __name__ == "__main__":
    unittest.main()
