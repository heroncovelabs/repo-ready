import dataclasses
import unittest
from decimal import Decimal

from repo_ready.yaml_scalar_type_coercer_c23p1 import (
    InvalidScalarError,
    ScalarKind,
    TypedScalar,
    classify_scalar,
    coerce_scalar,
)


class TestClassifyNull(unittest.TestCase):
    def test_null_spellings(self) -> None:
        for token in ("", "~", "null", "Null", "NULL"):
            with self.subTest(token=token):
                self.assertIs(classify_scalar(token), ScalarKind.NULL)

    def test_null_lookalikes_are_strings(self) -> None:
        for token in ("nul", "NULLS", "nil", "None", "~~", "n"):
            with self.subTest(token=token):
                self.assertIs(classify_scalar(token), ScalarKind.STRING)


class TestClassifyBool(unittest.TestCase):
    def test_bool_spellings(self) -> None:
        for token in ("true", "True", "TRUE", "false", "False", "FALSE"):
            with self.subTest(token=token):
                self.assertIs(classify_scalar(token), ScalarKind.BOOL)

    def test_bool_lookalikes_are_strings(self) -> None:
        for token in ("tRue", "fAlse", "yes", "no", "on", "off", "y", "truey"):
            with self.subTest(token=token):
                self.assertIs(classify_scalar(token), ScalarKind.STRING)


class TestClassifyInt(unittest.TestCase):
    def test_decimal_ints(self) -> None:
        for token in ("0", "7", "-7", "+7", "007", "1234567890"):
            with self.subTest(token=token):
                self.assertIs(classify_scalar(token), ScalarKind.INT)

    def test_octal_and_hex_ints(self) -> None:
        for token in ("0o17", "0o0", "0x1F", "0xabcdef", "0x0"):
            with self.subTest(token=token):
                self.assertIs(classify_scalar(token), ScalarKind.INT)

    def test_int_lookalikes_are_not_ints(self) -> None:
        for token in ("+", "-", "0x", "0o", "0o8", "0xG1", "0O17", "0X1F", "1_000", "0b101"):
            with self.subTest(token=token):
                self.assertIsNot(classify_scalar(token), ScalarKind.INT)


class TestClassifyDecimal(unittest.TestCase):
    def test_float_forms(self) -> None:
        for token in ("1.5", "-1.5", "+1.5", "1.", ".5", "-.5", "1e3", "1E+3", "1.5e-3", "0.0"):
            with self.subTest(token=token):
                self.assertIs(classify_scalar(token), ScalarKind.DECIMAL)

    def test_special_floats(self) -> None:
        for token in (".inf", ".Inf", ".INF", "-.inf", "+.Inf", ".nan", ".NaN", ".NAN"):
            with self.subTest(token=token):
                self.assertIs(classify_scalar(token), ScalarKind.DECIMAL)

    def test_float_lookalikes_are_strings(self) -> None:
        for token in (".", "e5", "1e", "1e+", "inf", "nan", "Infinity", ".infinity", ".iNf", "1.2.3", "--1.5"):
            with self.subTest(token=token):
                self.assertIs(classify_scalar(token), ScalarKind.STRING)


class TestClassifyString(unittest.TestCase):
    def test_plain_text_is_string(self) -> None:
        for token in ("hello", "repo-ready", "v1.2.3", "a b", "/usr/bin", "0.4.0-rc1"):
            with self.subTest(token=token):
                self.assertIs(classify_scalar(token), ScalarKind.STRING)

    def test_whitespace_is_not_stripped(self) -> None:
        for token in (" true", "true ", " 1", "1 ", " ", "\t"):
            with self.subTest(token=token):
                self.assertIs(classify_scalar(token), ScalarKind.STRING)


class TestCoerceValues(unittest.TestCase):
    def test_null_coerces_to_none(self) -> None:
        for token in ("", "~", "null", "Null", "NULL"):
            with self.subTest(token=token):
                self.assertEqual(coerce_scalar(token), TypedScalar(ScalarKind.NULL, None))

    def test_bool_coerces_to_bool(self) -> None:
        for token in ("true", "True", "TRUE"):
            with self.subTest(token=token):
                result = coerce_scalar(token)
                self.assertIs(result.value, True)
                self.assertIs(result.kind, ScalarKind.BOOL)
        for token in ("false", "False", "FALSE"):
            with self.subTest(token=token):
                result = coerce_scalar(token)
                self.assertIs(result.value, False)
                self.assertIs(result.kind, ScalarKind.BOOL)

    def test_decimal_int_values(self) -> None:
        cases = {"0": 0, "7": 7, "-7": -7, "+7": 7, "007": 7, "-0": 0, "1234567890": 1234567890}
        for token, expected in cases.items():
            with self.subTest(token=token):
                result = coerce_scalar(token)
                self.assertEqual(result.value, expected)
                self.assertIs(type(result.value), int)
                self.assertIs(result.kind, ScalarKind.INT)

    def test_octal_and_hex_values(self) -> None:
        cases = {"0o17": 15, "0o0": 0, "0x1F": 31, "0xabcdef": 0xABCDEF, "0x0": 0}
        for token, expected in cases.items():
            with self.subTest(token=token):
                self.assertEqual(coerce_scalar(token).value, expected)

    def test_big_int_is_exact(self) -> None:
        token = "9" * 100
        self.assertEqual(coerce_scalar(token).value, int(token))

    def test_decimal_values_are_decimal(self) -> None:
        cases = {
            "1.5": Decimal("1.5"),
            "-1.5": Decimal("-1.5"),
            "+1.5": Decimal("1.5"),
            "1.": Decimal("1"),
            ".5": Decimal("0.5"),
            "-.5": Decimal("-0.5"),
            "1e3": Decimal("1E+3"),
            "1.5e-3": Decimal("0.0015"),
        }
        for token, expected in cases.items():
            with self.subTest(token=token):
                result = coerce_scalar(token)
                self.assertIs(result.kind, ScalarKind.DECIMAL)
                self.assertIs(type(result.value), Decimal)
                self.assertEqual(result.value, expected)

    def test_decimal_keeps_precision(self) -> None:
        value = coerce_scalar("0.1000000000000000000001").value
        self.assertEqual(value, Decimal("0.1000000000000000000001"))

    def test_special_floats(self) -> None:
        self.assertEqual(coerce_scalar(".inf").value, Decimal("Infinity"))
        self.assertEqual(coerce_scalar("+.Inf").value, Decimal("Infinity"))
        self.assertEqual(coerce_scalar("-.INF").value, Decimal("-Infinity"))
        nan = coerce_scalar(".NaN").value
        self.assertIs(type(nan), Decimal)
        self.assertTrue(nan.is_nan())

    def test_string_is_returned_unchanged(self) -> None:
        for token in ("hello", " true", "true ", "1_000", "v1.2.3", "~~"):
            with self.subTest(token=token):
                result = coerce_scalar(token)
                self.assertIs(result.kind, ScalarKind.STRING)
                self.assertEqual(result.value, token)
                self.assertIs(type(result.value), str)


class TestCoerceDeterminism(unittest.TestCase):
    def test_repeated_calls_are_identical(self) -> None:
        tokens = ["", "true", "42", "0x1F", "1.5", ".nan", "text"]
        # repr is compared because Decimal('NaN') never equals itself.
        first = [repr(coerce_scalar(t)) for t in tokens]
        second = [repr(coerce_scalar(t)) for t in tokens]
        self.assertEqual(first, second)

    def test_typed_scalar_is_frozen(self) -> None:
        result = coerce_scalar("1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.value = 2  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_non_string_tokens_raise_type_error(self) -> None:
        for token in (None, 1, 1.5, True, b"true", ["a"]):
            with self.subTest(token=token):
                with self.assertRaises(TypeError):
                    classify_scalar(token)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    coerce_scalar(token)  # type: ignore[arg-type]

    def test_line_breaks_are_rejected(self) -> None:
        for token in ("a\nb", "true\n", "1\r", "x\x85y", "x\u2028y", "x\u2029"):
            with self.subTest(token=repr(token)):
                with self.assertRaises(InvalidScalarError):
                    classify_scalar(token)
                with self.assertRaises(InvalidScalarError):
                    coerce_scalar(token)

    def test_invalid_scalar_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(InvalidScalarError, ValueError))

    def test_oversized_int_raises_invalid_scalar_error(self) -> None:
        token = "1" * 5000
        self.assertIs(classify_scalar(token), ScalarKind.INT)
        with self.assertRaises(InvalidScalarError):
            coerce_scalar(token)


if __name__ == "__main__":
    unittest.main()
