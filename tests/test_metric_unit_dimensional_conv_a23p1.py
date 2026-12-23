import unittest
from decimal import Decimal

from repo_ready.metric_unit_dimensional_conv_a23p1 import (
    IncompatibleDimensionError,
    UnitConversionError,
    convert,
    dimension_of,
    supported_units,
)


class TestLengthMass(unittest.TestCase):
    def test_length(self) -> None:
        self.assertEqual(convert("1", "km", "m"), Decimal(1000))
        self.assertEqual(convert(1, "mi", "ft"), Decimal(5280))
        self.assertEqual(convert(Decimal("2.54"), "cm", "in"), Decimal(1))
        self.assertEqual(convert(3, "ft", "yd"), Decimal(1))
        self.assertEqual(convert(1, "m", "mm"), Decimal(1000))

    def test_mass(self) -> None:
        self.assertEqual(convert(1, "lb", "oz"), Decimal(16))
        self.assertEqual(convert(1, "t", "kg"), Decimal(1000))
        self.assertEqual(convert("500", "mg", "g"), Decimal("0.5"))
        self.assertEqual(convert(1, "kg", "ug"), Decimal(10) ** 9)

    def test_identity_and_zero(self) -> None:
        self.assertEqual(convert("12.5", "m", "m"), Decimal("12.5"))
        self.assertEqual(convert(0, "km", "mi"), Decimal(0))
        self.assertEqual(convert(" -2 ", "m", "cm"), Decimal(-200))

    def test_deterministic(self) -> None:
        self.assertEqual(
            str(convert(1, "m", "mi")), str(convert(1, "m", "mi"))
        )


class TestTemperature(unittest.TestCase):
    def test_known_points(self) -> None:
        self.assertEqual(convert(0, "C", "K"), Decimal("273.15"))
        self.assertEqual(convert(100, "C", "F"), Decimal(212))
        self.assertEqual(convert(32, "F", "C"), Decimal(0))
        self.assertEqual(convert(-40, "F", "C"), Decimal(-40))
        self.assertEqual(convert("273.15", "K", "C"), Decimal(0))

    def test_absolute_zero_allowed_below_rejected(self) -> None:
        self.assertEqual(convert(0, "K", "C"), Decimal("-273.15"))
        with self.assertRaises(UnitConversionError):
            convert("-273.16", "C", "K")
        with self.assertRaises(UnitConversionError):
            convert(-1, "K", "F")
        with self.assertRaises(UnitConversionError):
            convert(-500, "F", "C")


class TestErrors(unittest.TestCase):
    def test_incompatible(self) -> None:
        for a, b in [("m", "kg"), ("kg", "C"), ("K", "ft")]:
            with self.assertRaises(IncompatibleDimensionError):
                convert(1, a, b)

    def test_incompatible_is_conversion_error(self) -> None:
        self.assertTrue(issubclass(IncompatibleDimensionError, UnitConversionError))

    def test_unknown_unit(self) -> None:
        for a, b in [("xx", "m"), ("m", "xx"), ("M", "m"), ("", "m")]:
            with self.assertRaises(UnitConversionError):
                convert(1, a, b)
        with self.assertRaises(UnitConversionError):
            dimension_of(5)  # type: ignore[arg-type]

    def test_bad_values(self) -> None:
        for bad in [1.5, True, None, "abc", "", "NaN", "Infinity", Decimal("NaN")]:
            with self.assertRaises(UnitConversionError):
                convert(bad, "m", "cm")  # type: ignore[arg-type]


class TestIntrospection(unittest.TestCase):
    def test_dimension_of(self) -> None:
        self.assertEqual(dimension_of("km"), "length")
        self.assertEqual(dimension_of("lb"), "mass")
        self.assertEqual(dimension_of("F"), "temperature")

    def test_supported_units(self) -> None:
        units = supported_units()
        self.assertEqual(list(units), ["length", "mass", "temperature"])
        self.assertEqual(units["temperature"], ("C", "F", "K"))


if __name__ == "__main__":
    unittest.main()
