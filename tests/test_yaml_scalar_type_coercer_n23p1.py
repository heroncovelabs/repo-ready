import unittest
from decimal import Decimal

from repo_ready.yaml_scalar_type_coercer_n23p1 import (
    ClassifiedScalar,
    ScalarCoercionError,
    ScalarType,
    classify_scalar,
    coerce_scalar,
    coerce_scalar_as,
)


class TestNullTokens(unittest.TestCase):
    def test_core_null_spellings(self) -> None:
        for token in ("null", "Null", "NULL", "~", ""):
            with self.subTest(token=token):
                self.assertEqual(
                    classify_scalar(token),
                    ClassifiedScalar(ScalarType.NULL, None),
                )

    def test_whitespace_only_token_is_empty_null(self) -> None:
        self.assertEqual(coerce_scalar("   "), None)
        self.assertEqual(coerce_scalar("\t"), None)

    def test_nul_word_variants_are_strings(self) -> None:
        for token in ("nul", "NUll", "nULL", "none", "None", "nil"):
            with self.subTest(token=token):
                self.assertEqual(classify_scalar(token).type, ScalarType.STR)


class TestBoolTokens(unittest.TestCase):
    def test_true_spellings(self) -> None:
        for token in ("true", "True", "TRUE"):
            with self.subTest(token=token):
                self.assertEqual(
                    classify_scalar(token),
                    ClassifiedScalar(ScalarType.BOOL, True),
                )

    def test_false_spellings(self) -> None:
        for token in ("false", "False", "FALSE"):
            with self.subTest(token=token):
                self.assertEqual(
                    classify_scalar(token),
                    ClassifiedScalar(ScalarType.BOOL, False),
                )

    def test_yaml11_bool_words_are_strings_in_core_schema(self) -> None:
        for token in ("yes", "No", "on", "OFF", "y", "n", "tRuE", "fAlSe"):
            with self.subTest(token=token):
                self.assertEqual(classify_scalar(token).type, ScalarType.STR)


class TestIntTokens(unittest.TestCase):
    def test_plain_decimal_integers(self) -> None:
        cases = {
            "0": 0,
            "7": 7,
            "42": 42,
            "+42": 42,
            "-42": -42,
            "+0": 0,
            "-0": 0,
            "007": 7,
            "0755": 755,
            "1234567890123456789012345678901234567890": (
                1234567890123456789012345678901234567890
            ),
        }
        for token, expected in cases.items():
            with self.subTest(token=token):
                self.assertEqual(
                    classify_scalar(token),
                    ClassifiedScalar(ScalarType.INT, expected),
                )

    def test_octal_integers(self) -> None:
        self.assertEqual(coerce_scalar("0o0"), 0)
        self.assertEqual(coerce_scalar("0o17"), 15)
        self.assertEqual(coerce_scalar("0o777"), 511)

    def test_hexadecimal_integers(self) -> None:
        self.assertEqual(coerce_scalar("0x0"), 0)
        self.assertEqual(coerce_scalar("0x1F"), 31)
        self.assertEqual(coerce_scalar("0x1f"), 31)
        self.assertEqual(coerce_scalar("0xDeadBeef"), 0xDEADBEEF)

    def test_signed_prefixed_integers_are_not_core_schema(self) -> None:
        for token in ("-0x1F", "+0o17", "+0x1F"):
            with self.subTest(token=token):
                self.assertEqual(classify_scalar(token).type, ScalarType.STR)

    def test_invalid_prefixed_digits_are_strings(self) -> None:
        for token in ("0o8", "0o", "0x", "0xG", "0b101", "0o17.5", "0x1p3"):
            with self.subTest(token=token):
                self.assertEqual(classify_scalar(token).type, ScalarType.STR)

    def test_underscores_and_separators_are_strings(self) -> None:
        for token in ("1_000", "1,000", "1 000"):
            with self.subTest(token=token):
                self.assertEqual(classify_scalar(token).type, ScalarType.STR)


class TestDecimalTokens(unittest.TestCase):
    def test_plain_decimal_numbers(self) -> None:
        cases = {
            "1.5": Decimal("1.5"),
            "-1.5": Decimal("-1.5"),
            "+1.5": Decimal("1.5"),
            "0.0": Decimal("0.0"),
            ".5": Decimal("0.5"),
            "-.5": Decimal("-0.5"),
            "1.": Decimal("1"),
            "007.5": Decimal("7.5"),
        }
        for token, expected in cases.items():
            with self.subTest(token=token):
                self.assertEqual(
                    classify_scalar(token),
                    ClassifiedScalar(ScalarType.DECIMAL, expected),
                )

    def test_exponent_forms(self) -> None:
        self.assertEqual(coerce_scalar("1e3"), Decimal("1E+3"))
        self.assertEqual(coerce_scalar("1E3"), Decimal("1E+3"))
        self.assertEqual(coerce_scalar("-1.2e-3"), Decimal("-1.2E-3"))
        self.assertEqual(coerce_scalar("+.5E+2"), Decimal("0.5E+2"))
        self.assertEqual(coerce_scalar("3.e1"), Decimal("3E+1"))

    def test_decimal_keeps_precision(self) -> None:
        value = coerce_scalar("0.1000000000000000000001")
        self.assertIsInstance(value, Decimal)
        self.assertEqual(value, Decimal("0.1000000000000000000001"))

    def test_infinity_spellings(self) -> None:
        for token in (".inf", ".Inf", ".INF", "+.inf", "+.Inf", "+.INF"):
            with self.subTest(token=token):
                self.assertEqual(coerce_scalar(token), Decimal("Infinity"))
        for token in ("-.inf", "-.Inf", "-.INF"):
            with self.subTest(token=token):
                self.assertEqual(coerce_scalar(token), Decimal("-Infinity"))

    def test_nan_spellings(self) -> None:
        for token in (".nan", ".NaN", ".NAN"):
            with self.subTest(token=token):
                value = coerce_scalar(token)
                self.assertIsInstance(value, Decimal)
                self.assertTrue(value.is_nan())

    def test_non_core_float_spellings_are_strings(self) -> None:
        for token in (
            ".", "-", "+", "1.2.3", "1e", "e3", "1e+", ".e3", "1__0.5",
            "inf", "Infinity", "-inf", ".infinity", "nan", ".nAn", "1,5",
            "1_0.5", "Ø",
        ):
            with self.subTest(token=token):
                self.assertEqual(classify_scalar(token).type, ScalarType.STR)

    def test_numbers_with_sign_and_inner_space_are_strings(self) -> None:
        self.assertEqual(classify_scalar("1 .5").type, ScalarType.STR)
        self.assertEqual(classify_scalar("- 1").type, ScalarType.STR)

    def test_unicode_digits_are_not_core_numbers(self) -> None:
        for token in ("١٢", "٣.٥", "４２", "½"):
            with self.subTest(token=token):
                self.assertEqual(classify_scalar(token).type, ScalarType.STR)


class TestStringTokens(unittest.TestCase):
    def test_plain_words_are_strings(self) -> None:
        for token in ("hello", "repo-ready", "a.b", "x y", "yes?", "-x"):
            with self.subTest(token=token):
                self.assertEqual(
                    classify_scalar(token),
                    ClassifiedScalar(ScalarType.STR, token),
                )

    def test_string_keeps_internal_content_verbatim(self) -> None:
        self.assertEqual(coerce_scalar("a  b\tc"), "a  b\tc")
        self.assertEqual(coerce_scalar("#comment-like"), "#comment-like")
        self.assertEqual(coerce_scalar("[1, 2]"), "[1, 2]")

    def test_unicode_strings(self) -> None:
        self.assertEqual(coerce_scalar("café"), "café")
        self.assertEqual(coerce_scalar("日本語"), "日本語")

    def test_surrounding_whitespace_is_trimmed_for_strings(self) -> None:
        self.assertEqual(coerce_scalar("  hello  "), "hello")
        self.assertEqual(coerce_scalar("\thello\t"), "hello")

    def test_zero_width_and_bom_characters_are_not_trimmed(self) -> None:
        self.assertEqual(coerce_scalar("\ufeffhello"), "\ufeffhello")
        self.assertEqual(classify_scalar("\ufefftrue").type, ScalarType.STR)


class TestTrimmingAndTypeResolution(unittest.TestCase):
    def test_surrounding_spaces_do_not_change_type(self) -> None:
        self.assertEqual(coerce_scalar("  true  "), True)
        self.assertEqual(coerce_scalar("\t42\t"), 42)
        self.assertEqual(coerce_scalar(" ~ "), None)
        self.assertEqual(coerce_scalar(" .inf "), Decimal("Infinity"))

    def test_value_is_always_one_of_the_core_types(self) -> None:
        tokens = ["null", "true", "-3", "0x1f", "1.5", ".nan", "word"]
        for token in tokens:
            with self.subTest(token=token):
                value = coerce_scalar(token)
                self.assertIn(type(value), (type(None), bool, int, Decimal, str))

    def test_bool_is_not_classified_as_int(self) -> None:
        self.assertIs(coerce_scalar("true"), True)
        self.assertNotEqual(classify_scalar("true").type, ScalarType.INT)

    def test_classification_is_deterministic(self) -> None:
        first = [classify_scalar(t) for t in ("0x1f", "1e3", "~", "x")]
        second = [classify_scalar(t) for t in ("0x1f", "1e3", "~", "x")]
        self.assertEqual(first, second)


class TestClassifiedScalarDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        classified = classify_scalar("1")
        with self.assertRaises(AttributeError):
            classified.value = 2  # type: ignore[misc]

    def test_equality_and_fields(self) -> None:
        self.assertEqual(
            ClassifiedScalar(ScalarType.INT, 1),
            classify_scalar("0x1"),
        )
        self.assertEqual(classify_scalar("x").type, ScalarType.STR)


class TestScalarTypeEnum(unittest.TestCase):
    def test_member_values(self) -> None:
        self.assertEqual(ScalarType.NULL.value, "null")
        self.assertEqual(ScalarType.BOOL.value, "bool")
        self.assertEqual(ScalarType.INT.value, "int")
        self.assertEqual(ScalarType.DECIMAL.value, "decimal")
        self.assertEqual(ScalarType.STR.value, "str")

    def test_exactly_five_members(self) -> None:
        self.assertEqual(len(ScalarType), 5)


class TestCoerceScalarAs(unittest.TestCase):
    def test_matching_types_return_values(self) -> None:
        self.assertIsNone(coerce_scalar_as("null", ScalarType.NULL))
        self.assertIs(coerce_scalar_as("TRUE", ScalarType.BOOL), True)
        self.assertEqual(coerce_scalar_as("0o10", ScalarType.INT), 8)
        self.assertEqual(coerce_scalar_as("2.5", ScalarType.DECIMAL), Decimal("2.5"))
        self.assertEqual(coerce_scalar_as("hi", ScalarType.STR), "hi")

    def test_mismatched_types_raise(self) -> None:
        cases = [
            ("42", ScalarType.STR),
            ("hi", ScalarType.INT),
            ("1.5", ScalarType.INT),
            ("1", ScalarType.DECIMAL),
            ("true", ScalarType.INT),
            ("~", ScalarType.BOOL),
            ("x", ScalarType.NULL),
            ("null", ScalarType.DECIMAL),
        ]
        for token, target in cases:
            with self.subTest(token=token, target=target):
                with self.assertRaises(ScalarCoercionError):
                    coerce_scalar_as(token, target)

    def test_str_target_rejects_numeric_tokens(self) -> None:
        with self.assertRaises(ScalarCoercionError):
            coerce_scalar_as("123", ScalarType.STR)

    def test_str_target_returns_trimmed_text(self) -> None:
        self.assertEqual(coerce_scalar_as("  word  ", ScalarType.STR), "word")

    def test_non_scalar_type_target_is_rejected(self) -> None:
        with self.assertRaises(ScalarCoercionError):
            coerce_scalar_as("1", "int")  # type: ignore[arg-type]
        with self.assertRaises(ScalarCoercionError):
            coerce_scalar_as("1", None)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_non_string_tokens_raise(self) -> None:
        for token in (None, 1, 1.5, True, b"true", ["true"], Decimal("1")):
            with self.subTest(token=token):
                with self.assertRaises(ScalarCoercionError):
                    classify_scalar(token)  # type: ignore[arg-type]
                with self.assertRaises(ScalarCoercionError):
                    coerce_scalar(token)  # type: ignore[arg-type]

    def test_multiline_tokens_raise(self) -> None:
        for token in ("a\nb", "true\n", "\n", "1\r\n2", "x\ry"):
            with self.subTest(token=token):
                with self.assertRaises(ScalarCoercionError):
                    classify_scalar(token)

    def test_coercion_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(ScalarCoercionError, ValueError))
        with self.assertRaises(ValueError):
            coerce_scalar_as("hi", ScalarType.INT)

    def test_invalid_input_message_names_the_type(self) -> None:
        with self.assertRaisesRegex(ScalarCoercionError, "int"):
            classify_scalar(1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
