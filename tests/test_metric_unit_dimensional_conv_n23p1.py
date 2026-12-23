import unittest
from decimal import Decimal, localcontext

from repo_ready.metric_unit_dimensional_conv_n23p1 import (
    IncompatibleDimensionError,
    UnitConversionError,
    UnknownUnitError,
    convert,
    dimension_of,
    supported_units,
)


class TestLengthConversion(unittest.TestCase):
    def test_metric_prefixes(self) -> None:
        self.assertEqual(convert(1, "km", "m"), Decimal("1000"))
        self.assertEqual(convert(1, "m", "km"), Decimal("0.001"))
        self.assertEqual(convert("2.5", "m", "cm"), Decimal("250"))
        self.assertEqual(convert(1, "mm", "um"), Decimal("1000"))
        self.assertEqual(convert(1, "nm", "m"), Decimal("1E-9"))

    def test_imperial_exact_factors(self) -> None:
        self.assertEqual(convert(1, "in", "cm"), Decimal("2.54"))
        self.assertEqual(convert(1, "ft", "in"), Decimal("12"))
        self.assertEqual(convert(1, "yd", "ft"), Decimal("3"))
        self.assertEqual(convert(1, "mi", "ft"), Decimal("5280"))
        self.assertEqual(convert(1, "mi", "km"), Decimal("1.609344"))

    def test_non_terminating_result_is_rounded_to_fixed_precision(self) -> None:
        self.assertEqual(
            convert(1, "m", "in"), Decimal("39.37007874015748031496062992125984")
        )

    def test_identity_and_zero(self) -> None:
        self.assertEqual(convert(Decimal("3.14"), "m", "m"), Decimal("3.14"))
        self.assertEqual(convert(0, "mi", "mm"), Decimal("0"))

    def test_negative_lengths_are_allowed(self) -> None:
        self.assertEqual(convert(-3, "ft", "yd"), Decimal("-1"))

    def test_round_trip_is_exact_for_terminating_factors(self) -> None:
        value = Decimal("123.456")
        self.assertEqual(convert(convert(value, "ft", "m"), "m", "ft"), value)


class TestMassConversion(unittest.TestCase):
    def test_metric(self) -> None:
        self.assertEqual(convert(1, "kg", "g"), Decimal("1000"))
        self.assertEqual(convert(1, "t", "kg"), Decimal("1000"))
        self.assertEqual(convert(1, "g", "mg"), Decimal("1000"))
        self.assertEqual(convert(1, "mg", "ug"), Decimal("1000"))

    def test_avoirdupois(self) -> None:
        self.assertEqual(convert(1, "lb", "kg"), Decimal("0.45359237"))
        self.assertEqual(convert(1, "lb", "oz"), Decimal("16"))
        self.assertEqual(convert(1, "oz", "g"), Decimal("28.349523125"))


class TestTemperatureConversion(unittest.TestCase):
    def test_reference_points(self) -> None:
        self.assertEqual(convert(0, "C", "K"), Decimal("273.15"))
        self.assertEqual(convert(100, "C", "F"), Decimal("212"))
        self.assertEqual(convert(32, "F", "C"), Decimal("0"))
        self.assertEqual(convert(-40, "C", "F"), Decimal("-40"))
        self.assertEqual(convert(-40, "F", "C"), Decimal("-40"))
        self.assertEqual(convert("273.15", "K", "C"), Decimal("0"))

    def test_absolute_zero_is_accepted(self) -> None:
        self.assertEqual(convert(0, "K", "F"), Decimal("-459.67"))
        self.assertEqual(convert("-273.15", "C", "K"), Decimal("0"))
        self.assertEqual(convert("-459.67", "F", "K"), Decimal("0"))

    def test_single_rounding_for_repeating_results(self) -> None:
        self.assertEqual(
            convert(100, "F", "C"), Decimal("37.77777777777777777777777777777778")
        )

    def test_below_absolute_zero_rejected(self) -> None:
        with self.assertRaisesRegex(UnitConversionError, "absolute zero"):
            convert("-0.01", "K", "C")
        with self.assertRaises(UnitConversionError):
            convert("-273.16", "C", "F")
        with self.assertRaises(UnitConversionError):
            convert(-460, "F", "K")


class TestIncompatibleDimensions(unittest.TestCase):
    def test_all_cross_dimension_pairs_rejected(self) -> None:
        for from_unit, to_unit in [
            ("m", "kg"),
            ("kg", "m"),
            ("C", "m"),
            ("ft", "F"),
            ("lb", "K"),
            ("K", "g"),
        ]:
            with self.subTest(from_unit=from_unit, to_unit=to_unit):
                with self.assertRaises(IncompatibleDimensionError):
                    convert(1, from_unit, to_unit)

    def test_error_message_names_dimensions(self) -> None:
        with self.assertRaisesRegex(
            IncompatibleDimensionError, r"length \(m\) to mass \(kg\)"
        ):
            convert(1, "m", "kg")

    def test_dimension_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(IncompatibleDimensionError, ValueError))


class TestInvalidInput(unittest.TestCase):
    def test_unknown_units(self) -> None:
        with self.assertRaisesRegex(UnknownUnitError, "furlong"):
            convert(1, "furlong", "m")
        with self.assertRaises(UnknownUnitError):
            convert(1, "m", "KM")
        with self.assertRaises(UnknownUnitError):
            convert(1, " m", "km")

    def test_non_string_unit(self) -> None:
        with self.assertRaises(UnknownUnitError):
            convert(1, None, "m")  # type: ignore[arg-type]

    def test_float_and_bool_values_rejected(self) -> None:
        for value in (1.5, True, None, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    convert(value, "m", "km")  # type: ignore[arg-type]

    def test_malformed_strings_rejected(self) -> None:
        for value in ("", "abc", "1,5", "1e"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(UnitConversionError, "invalid numeric"):
                    convert(value, "m", "km")

    def test_non_finite_values_rejected(self) -> None:
        for value in ("NaN", "Infinity", Decimal("-Inf"), Decimal("sNaN")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(UnitConversionError, "finite"):
                    convert(value, "C", "K")

    def test_string_values_are_stripped(self) -> None:
        self.assertEqual(convert(" 2 ", "km", "m"), Decimal("2000"))


class TestDeterminism(unittest.TestCase):
    def test_result_independent_of_ambient_context(self) -> None:
        expected = convert(1, "m", "in")
        with localcontext() as ctx:
            ctx.prec = 5
            self.assertEqual(convert(1, "m", "in"), expected)

    def test_repeated_calls_identical(self) -> None:
        results = {str(convert(7, "F", "K")) for _ in range(5)}
        self.assertEqual(len(results), 1)


class TestMetadata(unittest.TestCase):
    def test_dimension_of(self) -> None:
        self.assertEqual(dimension_of("mi"), "length")
        self.assertEqual(dimension_of("oz"), "mass")
        self.assertEqual(dimension_of("F"), "temperature")
        with self.assertRaises(UnknownUnitError):
            dimension_of("x")

    def test_supported_units_sorted_and_complete(self) -> None:
        units = supported_units()
        self.assertEqual(list(units), sorted(units))
        for unit in ("m", "kg", "K", "C", "F", "lb", "mi"):
            self.assertIn(unit, units)


if __name__ == "__main__":
    unittest.main()
