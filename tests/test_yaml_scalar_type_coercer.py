import unittest
from decimal import Decimal

from repo_ready.yaml_scalar_type_coercer import (
    ScalarKind,
    ScalarTypeError,
    classify_scalar,
    coerce_scalar,
    coerce_scalars,
)


class TestYamlScalarTypeCoercer(unittest.TestCase):
    def test_null(self) -> None:
        for t in ["", "~", "null", "Null", "NULL"]:
            self.assertEqual(classify_scalar(t), ScalarKind.NULL)
            self.assertIsNone(coerce_scalar(t))

    def test_bool(self) -> None:
        for t in ["true", "True", "TRUE"]:
            self.assertIs(coerce_scalar(t), True)
        for t in ["false", "False", "FALSE"]:
            self.assertIs(coerce_scalar(t), False)

    def test_yaml11_booleans_are_strings(self) -> None:
        for t in ["yes", "no", "on", "off", "y", "n", "tRUE", "nULL"]:
            self.assertEqual(classify_scalar(t), ScalarKind.STRING)
            self.assertEqual(coerce_scalar(t), t)

    def test_int(self) -> None:
        cases = {"0": 0, "12": 12, "-5": -5, "+7": 7, "007": 7,
                 "0o17": 15, "0xFF": 255, "0xa": 10}
        for t, v in cases.items():
            self.assertEqual(classify_scalar(t), ScalarKind.INT)
            self.assertEqual(coerce_scalar(t), v)
            self.assertIs(type(coerce_scalar(t)), int)

    def test_decimal(self) -> None:
        cases = {"1.5": "1.5", "-0.25": "-0.25", ".5": "0.5", "1.": "1",
                 "1e3": "1E+3", "1.5E-2": "0.015", "+.5e1": "5"}
        for t, v in cases.items():
            self.assertEqual(classify_scalar(t), ScalarKind.DECIMAL)
            self.assertEqual(coerce_scalar(t), Decimal(v))

    def test_inf_nan(self) -> None:
        self.assertEqual(coerce_scalar(".inf"), Decimal("Infinity"))
        self.assertEqual(coerce_scalar("+.Inf"), Decimal("Infinity"))
        self.assertEqual(coerce_scalar("-.INF"), Decimal("-Infinity"))
        for t in [".nan", ".NaN", ".NAN"]:
            self.assertTrue(coerce_scalar(t).is_nan())  # type: ignore[union-attr]

    def test_non_core_numbers_are_strings(self) -> None:
        for t in ["0b101", "0O17", "0XFF", "0o8", "0x", "1_000", "+", "-", ".",
                  "e5", "1e", "inf", "nan", "NaN", ".nAn", "1.2.3", "0x1G",
                  "１２", "1 2", "--1"]:
            self.assertEqual(classify_scalar(t), ScalarKind.STRING, t)
            self.assertEqual(coerce_scalar(t), t)

    def test_no_whitespace_stripping(self) -> None:
        for t in [" 1", "1 ", "true ", " null", "1\n", "\n"]:
            self.assertEqual(classify_scalar(t), ScalarKind.STRING)
            self.assertEqual(coerce_scalar(t), t)

    def test_plain_string(self) -> None:
        self.assertEqual(coerce_scalar("hello"), "hello")

    def test_invalid_input(self) -> None:
        for bad in [None, 1, True, b"1", 1.5, ["a"]]:
            with self.assertRaises(ScalarTypeError):
                classify_scalar(bad)  # type: ignore[arg-type]
            with self.assertRaises(ScalarTypeError):
                coerce_scalar(bad)  # type: ignore[arg-type]
        self.assertTrue(issubclass(ScalarTypeError, ValueError))

    def test_coerce_scalars(self) -> None:
        self.assertEqual(coerce_scalars(["1", "true", "~", "x", "1.5"]),
                         [1, True, None, "x", Decimal("1.5")])
        self.assertEqual(coerce_scalars([]), [])
        with self.assertRaises(ScalarTypeError):
            coerce_scalars(["1", 2])  # type: ignore[list-item]

    def test_deterministic(self) -> None:
        self.assertEqual(coerce_scalar("0x1f"), coerce_scalar("0x1f"))


if __name__ == "__main__":
    unittest.main()
