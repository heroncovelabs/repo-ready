import sys
import unittest
from decimal import Decimal, InvalidOperation, localcontext

from repo_ready.yaml_scalar_type_coercer_a23p1 import classify_scalar, coerce_scalar


class TestYamlScalarTypeCoercer(unittest.TestCase):
    def assert_resolves(self, token: str, kind: str, expected: object) -> None:
        with self.subTest(token=token):
            self.assertEqual(classify_scalar(token), kind)
            value = coerce_scalar(token)
            self.assertIs(type(value), type(expected))
            # ``str`` also checks signed zero and written precision.
            self.assertEqual(str(value), str(expected))

    def test_null(self) -> None:
        for token in ("", "~", "null", "Null", "NULL"):
            self.assert_resolves(token, "null", None)

    def test_bool(self) -> None:
        for token in ("true", "True", "TRUE"):
            self.assert_resolves(token, "bool", True)
        for token in ("false", "False", "FALSE"):
            self.assert_resolves(token, "bool", False)

    def test_int(self) -> None:
        cases = {
            "0": 0,
            "-0": 0,
            "+12": 12,
            "-19": -19,
            "010": 10,
            "-007": -7,
            "0o17": 15,
            "0x1F": 31,
            "0xabCD": 43981,
            "123456789012345678901234567890": 123456789012345678901234567890,
        }
        for token, expected in cases.items():
            self.assert_resolves(token, "int", expected)

    def test_finite_decimal(self) -> None:
        tokens = (
            "0.0", "-0.0", "1.50", ".5", "-.5", "+.5", "1.", "1e3", "1E+3",
            "-2.5e-3", "12.e2", ".5E1", "0.1000000000000000000000000000001",
        )
        for token in tokens:
            self.assert_resolves(token, "decimal", Decimal(token))

    def test_infinity_and_nan(self) -> None:
        for suffix in ("inf", "Inf", "INF"):
            self.assert_resolves(f".{suffix}", "decimal", Decimal("Infinity"))
            self.assert_resolves(f"+.{suffix}", "decimal", Decimal("Infinity"))
            self.assert_resolves(f"-.{suffix}", "decimal", Decimal("-Infinity"))
        for token in (".nan", ".NaN", ".NAN"):
            self.assert_resolves(token, "decimal", Decimal("NaN"))

    def test_non_core_forms_stay_strings(self) -> None:
        tokens = (
            # YAML 1.1 spellings and other case variants
            "yes", "Yes", "no", "on", "off", "y", "n", "tRue", "nULL", "none", "None",
            "1_000", "0b101", "1:30", "1,000", "2001-12-14",
            # radix forms allow neither a sign, an upper-case prefix nor no digits
            "-0x1F", "+0o7", "0X1F", "0O7", "0x", "0o", "0o8", "0xG",
            # near-numbers
            "+", "-", ".", "+.", "e5", ".e5", "1e", "1e+", "1.2.3", "--1", "1.5f",
            "inf", "Infinity", "nan", "NaN", ".iNf", ".Nan", "+.nan", "-.nan",
            # non-ASCII digits
            "\u0661\u0662", "\uff11.5",
            # whitespace and quotes are part of the token
            " ", " 1", "1 ", "1\n", "true\n", "null\n", '"1"', "'true'",
        )
        for token in tokens:
            self.assert_resolves(token, "string", token)

    def test_non_string_input_raises_type_error(self) -> None:
        for token in (None, True, 1, 1.5, b"1", Decimal("1")):
            for function in (classify_scalar, coerce_scalar):
                with self.subTest(token=token, function=function.__name__):
                    with self.assertRaises(TypeError):
                        function(token)

    def test_oversized_integer_raises_value_error(self) -> None:
        previous = sys.get_int_max_str_digits()
        sys.set_int_max_str_digits(640)
        self.addCleanup(sys.set_int_max_str_digits, previous)
        token = "1" * 641
        self.assertEqual(classify_scalar(token), "int")
        with self.assertRaises(ValueError):
            coerce_scalar(token)

    def test_out_of_range_exponent_raises_regardless_of_context(self) -> None:
        token = "1e" + "9" * 30
        self.assertEqual(classify_scalar(token), "decimal")
        for trapped in (True, False):
            with self.subTest(trapped=trapped), localcontext() as context:
                context.traps[InvalidOperation] = trapped
                with self.assertRaises(ValueError):
                    coerce_scalar(token)

    def test_decimal_context_does_not_round(self) -> None:
        with localcontext() as context:
            context.prec = 2
            self.assertEqual(str(coerce_scalar("3.14159")), "3.14159")


if __name__ == "__main__":
    unittest.main()
