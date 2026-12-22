import unittest
from decimal import Decimal

from repo_ready.metric_unit_dimensional_conv import (
    Dimension,
    DimensionMismatchError,
    InvalidValueError,
    UnitError,
    UnknownUnitError,
    convert,
    unit_dimension,
)


class TestUnitDimension(unittest.TestCase):
    def test_length_mass_and_temperature_units(self) -> None:
        for unit in ("nm", "um", "mm", "cm", "m", "km"):
            self.assertIs(unit_dimension(unit), Dimension.LENGTH)
        for unit in ("ug", "mg", "g", "kg", "t"):
            self.assertIs(unit_dimension(unit), Dimension.MASS)
        for unit in ("C", "K"):
            self.assertIs(unit_dimension(unit), Dimension.TEMPERATURE)

    def test_unknown_unit_raises(self) -> None:
        with self.assertRaises(UnknownUnitError):
            unit_dimension("parsec")

    def test_unit_symbols_are_case_sensitive(self) -> None:
        with self.assertRaises(UnknownUnitError):
            unit_dimension("KM")
        with self.assertRaises(UnknownUnitError):
            unit_dimension("c")

    def test_non_string_unit_raises(self) -> None:
        with self.assertRaises(UnknownUnitError):
            unit_dimension(None)  # type: ignore[arg-type]


class TestLengthConversion(unittest.TestCase):
    def test_kilometres_to_metres(self) -> None:
        self.assertEqual(convert(2, "km", "m"), Decimal("2000"))

    def test_metres_to_millimetres(self) -> None:
        self.assertEqual(convert("1.5", "m", "mm"), Decimal("1500"))

    def test_centimetres_to_metres_is_exact(self) -> None:
        self.assertEqual(convert("250", "cm", "m"), Decimal("2.50"))

    def test_nanometres_to_micrometres(self) -> None:
        self.assertEqual(convert(1, "nm", "um"), Decimal("0.001"))

    def test_same_unit_is_identity(self) -> None:
        self.assertEqual(convert("3.14159", "m", "m"), Decimal("3.14159"))

    def test_no_float_rounding_artifacts(self) -> None:
        # Decimal inputs stay exact where binary floats would drift.
        self.assertEqual(convert("0.1", "km", "mm"), Decimal("100000"))
        self.assertEqual(convert("0.3", "m", "cm"), Decimal("30"))

    def test_round_trip_is_exact(self) -> None:
        value = Decimal("12.345678901234")
        there = convert(value, "km", "nm")
        self.assertEqual(convert(there, "nm", "km"), value)


class TestMassConversion(unittest.TestCase):
    def test_kilograms_to_grams(self) -> None:
        self.assertEqual(convert("1.25", "kg", "g"), Decimal("1250"))

    def test_tonnes_to_kilograms(self) -> None:
        self.assertEqual(convert(3, "t", "kg"), Decimal("3000"))

    def test_milligrams_to_micrograms(self) -> None:
        self.assertEqual(convert(1, "mg", "ug"), Decimal("1000"))

    def test_grams_to_tonnes_small_value(self) -> None:
        self.assertEqual(convert(1, "g", "t"), Decimal("0.000001"))

    def test_same_unit_is_identity(self) -> None:
        self.assertEqual(convert("7", "kg", "kg"), Decimal("7"))


class TestTemperatureConversion(unittest.TestCase):
    def test_celsius_to_kelvin(self) -> None:
        self.assertEqual(convert(0, "C", "K"), Decimal("273.15"))
        self.assertEqual(convert("100", "C", "K"), Decimal("373.15"))

    def test_kelvin_to_celsius(self) -> None:
        self.assertEqual(convert("273.15", "K", "C"), Decimal("0.00"))
        self.assertEqual(convert(0, "K", "C"), Decimal("-273.15"))

    def test_absolute_zero_is_allowed(self) -> None:
        self.assertEqual(convert("-273.15", "C", "K"), Decimal("0.00"))

    def test_same_unit_is_identity(self) -> None:
        self.assertEqual(convert("-40", "C", "C"), Decimal("-40"))

    def test_negative_kelvin_is_rejected(self) -> None:
        with self.assertRaises(InvalidValueError):
            convert(-1, "K", "C")
        with self.assertRaises(InvalidValueError):
            convert("-0.01", "K", "C")


class TestDimensionMismatch(unittest.TestCase):
    def test_length_to_mass_is_rejected(self) -> None:
        with self.assertRaises(DimensionMismatchError):
            convert(1, "m", "kg")

    def test_mass_to_temperature_is_rejected(self) -> None:
        with self.assertRaises(DimensionMismatchError):
            convert(1, "g", "C")

    def test_temperature_to_length_is_rejected(self) -> None:
        with self.assertRaises(DimensionMismatchError):
            convert(10, "K", "mm")

    def test_mismatch_is_a_unit_error(self) -> None:
        with self.assertRaises(UnitError):
            convert(1, "m", "g")


class TestInvalidInput(unittest.TestCase):
    def test_unknown_source_unit(self) -> None:
        with self.assertRaises(UnknownUnitError):
            convert(1, "furlong", "m")

    def test_unknown_target_unit(self) -> None:
        with self.assertRaises(UnknownUnitError):
            convert(1, "m", "furlong")

    def test_float_is_rejected(self) -> None:
        with self.assertRaises(InvalidValueError):
            convert(1.5, "m", "cm")  # type: ignore[arg-type]

    def test_bool_is_rejected(self) -> None:
        with self.assertRaises(InvalidValueError):
            convert(True, "m", "cm")  # type: ignore[arg-type]

    def test_non_numeric_string_is_rejected(self) -> None:
        with self.assertRaises(InvalidValueError):
            convert("ten", "m", "cm")

    def test_nan_and_infinity_are_rejected(self) -> None:
        for bad in ("NaN", "Infinity", "-Infinity", "sNaN"):
            with self.subTest(value=bad):
                with self.assertRaises(InvalidValueError):
                    convert(bad, "m", "cm")

    def test_unsupported_value_type_is_rejected(self) -> None:
        with self.assertRaises(InvalidValueError):
            convert([1], "m", "cm")  # type: ignore[arg-type]

    def test_all_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            convert(1, "m", "kg")

    def test_whitespace_around_numeric_string_is_accepted(self) -> None:
        self.assertEqual(convert(" 5 ", "m", "cm"), Decimal("500"))


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_return_equal_results(self) -> None:
        first = convert("1234.5678", "km", "cm")
        for _ in range(5):
            self.assertEqual(convert("1234.5678", "km", "cm"), first)


if __name__ == "__main__":
    unittest.main()
