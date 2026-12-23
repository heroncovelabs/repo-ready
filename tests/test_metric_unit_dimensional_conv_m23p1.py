import unittest
from decimal import Decimal

from repo_ready.metric_unit_dimensional_conv_m23p1 import (
    Dimension,
    IncompatibleDimensionError,
    InvalidValueError,
    UnitConversionError,
    UnknownUnitError,
    convert,
    dimension_of,
    is_compatible,
    supported_units,
)


class TestSupportedUnits(unittest.TestCase):
    def test_lists_all_units_sorted(self) -> None:
        self.assertEqual(
            supported_units(),
            ("C", "K", "cm", "g", "kg", "km", "m", "mg", "mm", "t"),
        )

    def test_dimension_lookup(self) -> None:
        for unit in ("km", "m", "cm", "mm"):
            self.assertIs(dimension_of(unit), Dimension.LENGTH)
        for unit in ("t", "kg", "g", "mg"):
            self.assertIs(dimension_of(unit), Dimension.MASS)
        for unit in ("C", "K"):
            self.assertIs(dimension_of(unit), Dimension.TEMPERATURE)

    def test_unknown_unit_rejected(self) -> None:
        for bad in ("", "ft", "M", "c", " m", "°C", "F"):
            with self.subTest(unit=bad), self.assertRaises(UnknownUnitError):
                dimension_of(bad)

    def test_non_string_unit_rejected(self) -> None:
        with self.assertRaises(TypeError):
            dimension_of(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            convert(1, 5, "m")  # type: ignore[arg-type]

    def test_is_compatible(self) -> None:
        self.assertTrue(is_compatible("km", "mm"))
        self.assertTrue(is_compatible("kg", "mg"))
        self.assertTrue(is_compatible("C", "K"))
        self.assertFalse(is_compatible("m", "kg"))
        self.assertFalse(is_compatible("K", "m"))

    def test_unknown_unit_is_unit_conversion_error(self) -> None:
        self.assertTrue(issubclass(UnknownUnitError, UnitConversionError))
        self.assertTrue(issubclass(UnitConversionError, ValueError))


class TestLengthConversion(unittest.TestCase):
    def test_metric_length_factors(self) -> None:
        cases = [
            ("1", "km", "m", "1000"),
            ("1", "m", "cm", "100"),
            ("1", "m", "mm", "1000"),
            ("1", "cm", "mm", "10"),
            ("1", "mm", "m", "0.001"),
            ("1", "mm", "km", "0.000001"),
            ("2.5", "km", "cm", "250000"),
            ("1500", "mm", "m", "1.5"),
            ("0.5", "m", "km", "0.0005"),
        ]
        for value, src, dst, expected in cases:
            with self.subTest(value=value, src=src, dst=dst):
                self.assertEqual(convert(value, src, dst), Decimal(expected))

    def test_identity_conversion_returns_value(self) -> None:
        self.assertEqual(convert("3.14159", "m", "m"), Decimal("3.14159"))
        self.assertEqual(convert(7, "km", "km"), Decimal(7))

    def test_round_trip_is_exact(self) -> None:
        value = Decimal("12345.6789")
        there = convert(value, "m", "mm")
        self.assertEqual(convert(there, "mm", "m"), value)


class TestMassConversion(unittest.TestCase):
    def test_metric_mass_factors(self) -> None:
        cases = [
            ("1", "t", "kg", "1000"),
            ("1", "kg", "g", "1000"),
            ("1", "g", "mg", "1000"),
            ("1", "mg", "g", "0.001"),
            ("1", "mg", "kg", "0.000001"),
            ("0.25", "kg", "g", "250"),
            ("2", "t", "mg", "2000000000"),
            ("1", "g", "t", "0.000001"),
        ]
        for value, src, dst, expected in cases:
            with self.subTest(value=value, src=src, dst=dst):
                self.assertEqual(convert(value, src, dst), Decimal(expected))

    def test_mass_round_trip_is_exact(self) -> None:
        value = Decimal("0.000123")
        self.assertEqual(convert(convert(value, "kg", "mg"), "mg", "kg"), value)


class TestTemperatureConversion(unittest.TestCase):
    def test_celsius_to_kelvin(self) -> None:
        self.assertEqual(convert("0", "C", "K"), Decimal("273.15"))
        self.assertEqual(convert("100", "C", "K"), Decimal("373.15"))
        self.assertEqual(convert("-273.15", "C", "K"), Decimal("0"))

    def test_kelvin_to_celsius(self) -> None:
        self.assertEqual(convert("0", "K", "C"), Decimal("-273.15"))
        self.assertEqual(convert("273.15", "K", "C"), Decimal("0"))
        self.assertEqual(convert("373.15", "K", "C"), Decimal("100"))

    def test_identity_conversion(self) -> None:
        self.assertEqual(convert("-40", "C", "C"), Decimal("-40"))

    def test_celsius_kelvin_round_trip_is_exact(self) -> None:
        for raw in ("-273.15", "-40", "0.001", "98.6", "1000000"):
            value = Decimal(raw)
            with self.subTest(value=raw):
                self.assertEqual(convert(convert(value, "C", "K"), "K", "C"), value)


class TestInputHandling(unittest.TestCase):
    def test_accepts_decimal_int_and_string(self) -> None:
        self.assertEqual(convert(Decimal("1.5"), "km", "m"), Decimal("1500"))
        self.assertEqual(convert(2, "km", "m"), Decimal("2000"))
        self.assertEqual(convert(" 2.5 ", "km", "m"), Decimal("2500"))

    def test_string_scientific_notation(self) -> None:
        self.assertEqual(convert("1E+3", "m", "m"), Decimal("1000"))
        self.assertEqual(convert("1e-3", "m", "mm"), Decimal("1"))

    def test_result_is_decimal(self) -> None:
        self.assertIsInstance(convert(1, "m", "cm"), Decimal)

    def test_float_rejected_to_avoid_binary_rounding(self) -> None:
        with self.assertRaises(TypeError):
            convert(1.5, "m", "cm")  # type: ignore[arg-type]

    def test_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            convert(True, "m", "cm")  # type: ignore[arg-type]

    def test_other_types_rejected(self) -> None:
        for bad in (None, [1], (1,), b"1", {"v": 1}):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                convert(bad, "m", "cm")  # type: ignore[arg-type]

    def test_unparseable_strings_rejected(self) -> None:
        for bad in ("", "   ", "abc", "1,5", "1.2.3", "m", "--1"):
            with self.subTest(value=bad), self.assertRaises(InvalidValueError):
                convert(bad, "m", "cm")

    def test_non_finite_values_rejected(self) -> None:
        for bad in ("NaN", "sNaN", "Infinity", "-Infinity", "inf", Decimal("NaN"), Decimal("-Infinity")):
            with self.subTest(value=bad), self.assertRaises(InvalidValueError):
                convert(bad, "C", "K")

    def test_invalid_value_is_unit_conversion_error(self) -> None:
        self.assertTrue(issubclass(InvalidValueError, UnitConversionError))


class TestDimensionMismatch(unittest.TestCase):
    def test_incompatible_dimensions_rejected(self) -> None:
        pairs = [
            ("m", "kg"),
            ("g", "mm"),
            ("K", "km"),
            ("C", "t"),
            ("mg", "K"),
        ]
        for src, dst in pairs:
            with self.subTest(src=src, dst=dst), self.assertRaises(IncompatibleDimensionError):
                convert("1", src, dst)

    def test_incompatible_error_names_both_dimensions(self) -> None:
        with self.assertRaises(IncompatibleDimensionError) as ctx:
            convert("1", "m", "kg")
        message = str(ctx.exception)
        self.assertIn("length", message)
        self.assertIn("mass", message)

    def test_incompatible_is_unit_conversion_error(self) -> None:
        self.assertTrue(issubclass(IncompatibleDimensionError, UnitConversionError))

    def test_unknown_unit_checked_before_value(self) -> None:
        with self.assertRaises(UnknownUnitError):
            convert("not-a-number", "ft", "m")


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_return_equal_results(self) -> None:
        first = [convert(str(n), "km", "mm") for n in range(1, 50)]
        second = [convert(str(n), "km", "mm") for n in range(1, 50)]
        self.assertEqual(first, second)

    def test_large_and_small_magnitudes_stay_exact(self) -> None:
        self.assertEqual(convert("1E+30", "t", "mg"), Decimal("1E+39"))
        self.assertEqual(convert("1E-30", "mg", "t"), Decimal("1E-39"))


if __name__ == "__main__":
    unittest.main()
