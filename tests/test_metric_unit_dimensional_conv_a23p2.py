import unittest
from decimal import Decimal, localcontext

from repo_ready.metric_unit_dimensional_conv_a23p2 import (
    PRECISION,
    IncompatibleDimensionError,
    UnknownUnitError,
    convert,
    dimension_of,
)

LENGTH = ("mm", "cm", "m", "km", "in", "ft", "yd", "mi")
MASS = ("mg", "g", "kg", "t", "oz", "lb")
TEMPERATURE = ("C", "F", "K")


class TestConvert(unittest.TestCase):
    def assert_cases(self, cases: list[tuple[str, str, str, str]]) -> None:
        for value, source, target, expected in cases:
            with self.subTest(value=value, source=source, target=target):
                self.assertEqual(convert(value, source, target), Decimal(expected))

    def test_length(self) -> None:
        self.assert_cases(
            [
                ("1", "km", "m", "1000"),
                ("1", "m", "cm", "100"),
                ("1", "cm", "mm", "10"),
                ("1", "in", "cm", "2.54"),
                ("1", "ft", "in", "12"),
                ("1", "yd", "ft", "3"),
                ("1", "mi", "ft", "5280"),
                ("1", "mi", "km", "1.609344"),
            ]
        )

    def test_mass(self) -> None:
        self.assert_cases(
            [
                ("1", "g", "mg", "1000"),
                ("1", "kg", "g", "1000"),
                ("1", "t", "kg", "1000"),
                ("1", "lb", "oz", "16"),
                ("1", "lb", "kg", "0.45359237"),
                ("1", "oz", "g", "28.349523125"),
            ]
        )

    def test_temperature(self) -> None:
        self.assert_cases(
            [
                ("0", "C", "K", "273.15"),
                ("0", "K", "C", "-273.15"),
                ("100", "C", "F", "212"),
                ("32", "F", "C", "0"),
                ("-40", "C", "F", "-40"),
                ("-40", "F", "C", "-40"),
                ("0", "K", "F", "-459.67"),
                ("-459.67", "F", "K", "0"),
            ]
        )

    def test_non_terminating_result_is_rounded_to_precision(self) -> None:
        self.assertEqual(PRECISION, 50)
        self.assertEqual(str(convert(1, "F", "C")), "-17." + "2" * 48)

    def test_same_unit_is_identity(self) -> None:
        for unit in LENGTH + MASS + TEMPERATURE:
            with self.subTest(unit=unit):
                self.assertEqual(convert("12.5", unit, unit), Decimal("12.5"))

    def test_accepted_value_types(self) -> None:
        for value in (2, "2", Decimal("2")):
            with self.subTest(value=value):
                result = convert(value, "km", "m")
                self.assertIsInstance(result, Decimal)
                self.assertEqual(result, Decimal("2000"))

    def test_edge_values_are_not_rejected(self) -> None:
        self.assert_cases(
            [
                ("0", "m", "ft", "0"),
                ("-5", "m", "cm", "-500"),
                ("-1", "K", "C", "-274.15"),
                ("1E+100", "km", "m", "1E+103"),
                ("1E-100", "g", "mg", "1E-97"),
            ]
        )

    def test_extreme_exponents(self) -> None:
        self.assert_cases(
            [
                ("1E+1000000000", "km", "m", "1E+1000000003"),
                ("1E-1000000000", "m", "km", "1E-1000000003"),
                ("1E+999999999999", "m", "m", "1E+999999999999"),
                ("1E+999999999999", "C", "K", "1E+999999999999"),
                ("1E-999999999999", "C", "K", "273.15"),
                ("1E+999999999999", "F", "C", "5." + "5" * 48 + "6E+999999999998"),
            ]
        )

    def test_out_of_exponent_range(self) -> None:
        for value, source, target in (
            ("1E+999999999999999999", "km", "m"),
            ("1E-1000000000000000060", "mm", "m"),
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    convert(value, source, target)

    def test_caller_context_has_no_effect(self) -> None:
        with localcontext() as context:
            context.prec = 2
            result = convert("123456", "m", "km")
        self.assertEqual(str(result), "123.456")


class TestDimensionOf(unittest.TestCase):
    def test_every_unit(self) -> None:
        for dimension, units in (
            ("length", LENGTH),
            ("mass", MASS),
            ("temperature", TEMPERATURE),
        ):
            for unit in units:
                with self.subTest(unit=unit):
                    self.assertEqual(dimension_of(unit), dimension)

    def test_errors(self) -> None:
        with self.assertRaises(UnknownUnitError):
            dimension_of("parsec")
        with self.assertRaises(TypeError):
            dimension_of(None)  # type: ignore[arg-type]


class TestErrors(unittest.TestCase):
    def test_incompatible_dimensions(self) -> None:
        for source, target in (
            ("m", "kg"),
            ("kg", "m"),
            ("m", "C"),
            ("K", "m"),
            ("lb", "F"),
            ("C", "g"),
        ):
            with self.subTest(source=source, target=target):
                with self.assertRaises(IncompatibleDimensionError):
                    convert(1, source, target)

    def test_unknown_units(self) -> None:
        for source, target in (("x", "m"), ("m", "x"), ("M", "m"), ("", "m"), (" m", "m")):
            with self.subTest(source=source, target=target):
                with self.assertRaises(UnknownUnitError):
                    convert(1, source, target)

    def test_custom_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(UnknownUnitError, ValueError))
        self.assertTrue(issubclass(IncompatibleDimensionError, ValueError))

    def test_non_str_unit(self) -> None:
        for source, target in ((1, "m"), ("m", None)):
            with self.subTest(source=source, target=target):
                with self.assertRaises(TypeError):
                    convert(1, source, target)  # type: ignore[arg-type]

    def test_wrong_value_type(self) -> None:
        for value in (1.5, True, None, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    convert(value, "m", "km")  # type: ignore[arg-type]

    def test_invalid_value(self) -> None:
        for value in ("", "abc", "NaN", "Infinity", "-Infinity", Decimal("sNaN")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    convert(value, "m", "km")


if __name__ == "__main__":
    unittest.main()
