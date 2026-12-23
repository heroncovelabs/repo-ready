import unittest
from decimal import Decimal

from repo_ready.yaml_scalar_type_coercer_m23p1 import ScalarType, classify, coerce


class TestClassifyAndCoerceNull(unittest.TestCase):
    def test_null_spellings(self) -> None:
        for token in ("", "~", "null", "Null", "NULL"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.NULL)
                self.assertIsNone(coerce(token))

    def test_null_variants_are_case_sensitive(self) -> None:
        for token in ("nULL", "nUll", "NuLL", "nil", "None", "~~", " ~"):
            with self.subTest(token=token):
                self.assertIsNot(classify(token), ScalarType.NULL)


class TestClassifyAndCoerceBool(unittest.TestCase):
    def test_true_spellings(self) -> None:
        for token in ("true", "True", "TRUE"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.BOOL)
                self.assertIs(coerce(token), True)

    def test_false_spellings(self) -> None:
        for token in ("false", "False", "FALSE"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.BOOL)
                self.assertIs(coerce(token), False)

    def test_yaml_1_1_booleans_are_strings(self) -> None:
        for token in ("yes", "no", "on", "off", "y", "n", "Yes", "ON", "tRUE"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.STRING)
                self.assertEqual(coerce(token), token)

    def test_bool_is_not_int(self) -> None:
        self.assertIsInstance(coerce("true"), bool)
        self.assertIsInstance(coerce("1"), int)
        self.assertIsNot(type(coerce("1")), bool)


class TestClassifyAndCoerceInt(unittest.TestCase):
    def test_decimal_integers(self) -> None:
        cases = {
            "0": 0,
            "7": 7,
            "-42": -42,
            "+42": 42,
            "-0": 0,
            "007": 7,
            "123456789012345678901234567890": 123456789012345678901234567890,
        }
        for token, expected in cases.items():
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.INT)
                value = coerce(token)
                self.assertIsInstance(value, int)
                self.assertEqual(value, expected)

    def test_octal_integers(self) -> None:
        cases = {"0o0": 0, "0o7": 7, "0o17": 15, "0o777": 511}
        for token, expected in cases.items():
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.INT)
                self.assertEqual(coerce(token), expected)

    def test_hex_integers(self) -> None:
        cases = {
            "0x0": 0,
            "0x1F": 31,
            "0x1f": 31,
            "0xdeadBEEF": 0xDEADBEEF,
        }
        for token, expected in cases.items():
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.INT)
                self.assertEqual(coerce(token), expected)

    def test_prefixes_must_be_lowercase(self) -> None:
        for token in ("0X1F", "0O17", "0B101"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.STRING)
                self.assertEqual(coerce(token), token)

    def test_signed_prefixed_integers_are_strings(self) -> None:
        for token in ("-0x1F", "+0x1F", "-0o17", "+0o17"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.STRING)

    def test_invalid_digits_are_strings(self) -> None:
        for token in ("0o8", "0o", "0x", "0xG1", "0b101", "1_000", "12a"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.STRING)

    def test_whitespace_is_not_stripped(self) -> None:
        for token in (" 1", "1 ", "\t1", " true", "null "):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.STRING)
                self.assertEqual(coerce(token), token)


class TestClassifyAndCoerceDecimal(unittest.TestCase):
    def test_decimal_floats(self) -> None:
        cases = {
            "1.5": Decimal("1.5"),
            "-0.0": Decimal("-0.0"),
            "+2.25": Decimal("2.25"),
            ".5": Decimal("0.5"),
            "-.5": Decimal("-0.5"),
            "5.": Decimal("5"),
            "1e3": Decimal("1E+3"),
            "1E-3": Decimal("0.001"),
            "6.02e23": Decimal("6.02E+23"),
            "1.e2": Decimal("1E+2"),
        }
        for token, expected in cases.items():
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.DECIMAL)
                value = coerce(token)
                self.assertIsInstance(value, Decimal)
                self.assertEqual(value, expected)

    def test_decimal_keeps_exact_representation(self) -> None:
        self.assertEqual(str(coerce("1.10")), "1.10")
        self.assertEqual(coerce("0.1") + coerce("0.2"), Decimal("0.3"))
        self.assertEqual(str(coerce("123456789.123456789123456789")),
                         "123456789.123456789123456789")

    def test_infinity_spellings(self) -> None:
        for token in (".inf", ".Inf", ".INF", "+.inf", "+.Inf", "+.INF"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.DECIMAL)
                self.assertEqual(coerce(token), Decimal("Infinity"))

    def test_negative_infinity_spellings(self) -> None:
        for token in ("-.inf", "-.Inf", "-.INF"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.DECIMAL)
                self.assertEqual(coerce(token), Decimal("-Infinity"))

    def test_nan_spellings(self) -> None:
        for token in (".nan", ".NaN", ".NAN"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.DECIMAL)
                value = coerce(token)
                self.assertIsInstance(value, Decimal)
                self.assertTrue(value.is_nan())

    def test_invalid_floats_are_strings(self) -> None:
        for token in (
            ".", "-", "+", "e5", "1e", "1e+", "1.2.3", "1,5", "1_0.5",
            "infinity", "Infinity", "inf", "nan", "NaN", "-inf", ".infinity",
            "0.5.", "--1", "1..0",
        ):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.STRING)
                self.assertEqual(coerce(token), token)


class TestClassifyAndCoerceString(unittest.TestCase):
    def test_plain_words_are_strings(self) -> None:
        for token in ("hello", "a", "~a", "nul", "nully", "1,000", "2026-12-23",
                      "1.2.3.4", "v1.0", "0x", "x1F", "@value"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.STRING)
                self.assertEqual(coerce(token), token)

    def test_unicode_digits_are_strings(self) -> None:
        for token in ("\u0661\u0662", "\uff11"):
            with self.subTest(token=token):
                self.assertIs(classify(token), ScalarType.STRING)

    def test_string_is_returned_unchanged(self) -> None:
        token = "Hello, World"
        self.assertIs(coerce(token), token)


class TestErrorHandling(unittest.TestCase):
    def test_non_str_inputs_raise_type_error(self) -> None:
        for value in (None, 1, 1.5, True, b"1", ["1"], Decimal("1")):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    classify(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    coerce(value)  # type: ignore[arg-type]

    def test_multi_line_tokens_raise_value_error(self) -> None:
        for token in ("1\n", "\n", "a\nb", "true\r\n", "\r", "1\r2"):
            with self.subTest(token=token):
                with self.assertRaises(ValueError):
                    classify(token)
                with self.assertRaises(ValueError):
                    coerce(token)


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_are_equal(self) -> None:
        tokens = ["", "~", "true", "0x1F", "-0.0", ".nan", "text"]
        for token in tokens:
            with self.subTest(token=token):
                first = coerce(token)
                second = coerce(token)
                if isinstance(first, Decimal) and first.is_nan():
                    self.assertTrue(second.is_nan())
                else:
                    self.assertEqual(first, second)
                self.assertIs(classify(token), classify(token))

    def test_classify_agrees_with_coerce_type(self) -> None:
        expected = {
            ScalarType.NULL: type(None),
            ScalarType.BOOL: bool,
            ScalarType.INT: int,
            ScalarType.DECIMAL: Decimal,
            ScalarType.STRING: str,
        }
        tokens = ["", "null", "false", "42", "0o7", "1.5", ".inf", "word"]
        for token in tokens:
            with self.subTest(token=token):
                self.assertIs(type(coerce(token)), expected[classify(token)])


if __name__ == "__main__":
    unittest.main()
