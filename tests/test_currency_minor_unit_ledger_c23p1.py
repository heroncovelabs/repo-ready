import unittest
from decimal import Decimal

from repo_ready.currency_minor_unit_ledger_c23p1 import (
    MINOR_UNIT_EXPONENTS,
    CurrencyError,
    CurrencyMismatchError,
    Money,
    minor_unit_exponent,
    total_in_currency,
)


class TestMinorUnitExponent(unittest.TestCase):
    def test_known_exponents(self) -> None:
        self.assertEqual(minor_unit_exponent("USD"), 2)
        self.assertEqual(minor_unit_exponent("JPY"), 0)
        self.assertEqual(minor_unit_exponent("KWD"), 3)
        self.assertEqual(minor_unit_exponent("CLF"), 4)

    def test_registry_only_contains_valid_exponents(self) -> None:
        self.assertTrue(MINOR_UNIT_EXPONENTS)
        self.assertEqual(set(MINOR_UNIT_EXPONENTS.values()), {0, 2, 3, 4})
        for code in MINOR_UNIT_EXPONENTS:
            self.assertRegex(code, r"^[A-Z]{3}$")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 840, b"USD"):
            with self.subTest(bad=bad):
                with self.assertRaises(CurrencyError):
                    minor_unit_exponent(bad)  # type: ignore[arg-type]

    def test_rejects_malformed_codes(self) -> None:
        for bad in ("", "US", "USDX", "usd", "U S", "US1", "éUR"):
            with self.subTest(bad=bad):
                with self.assertRaises(CurrencyError):
                    minor_unit_exponent(bad)

    def test_rejects_unknown_code(self) -> None:
        with self.assertRaises(CurrencyError):
            minor_unit_exponent("XXQ")

    def test_currency_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CurrencyError, ValueError))
        self.assertTrue(issubclass(CurrencyMismatchError, TypeError))


class TestMoneyConstruction(unittest.TestCase):
    def test_direct_construction(self) -> None:
        m = Money(123, "USD")
        self.assertEqual(m.minor_units, 123)
        self.assertEqual(m.currency, "USD")

    def test_rejects_non_int_minor_units(self) -> None:
        for bad in (1.0, "1", None, Decimal("1"), True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Money(bad, "USD")  # type: ignore[arg-type]

    def test_rejects_unknown_currency(self) -> None:
        with self.assertRaises(CurrencyError):
            Money(1, "ZZZ")

    def test_is_immutable(self) -> None:
        m = Money(1, "USD")
        with self.assertRaises(AttributeError):
            m.minor_units = 2  # type: ignore[misc]

    def test_hashable_and_equal_by_value(self) -> None:
        self.assertEqual(Money(5, "EUR"), Money(5, "EUR"))
        self.assertNotEqual(Money(5, "EUR"), Money(5, "USD"))
        self.assertEqual(len({Money(5, "EUR"), Money(5, "EUR")}), 1)


class TestFromMajor(unittest.TestCase):
    def test_string_amounts_two_places(self) -> None:
        self.assertEqual(Money.from_major("12.34", "USD").minor_units, 1234)
        self.assertEqual(Money.from_major("0.05", "USD").minor_units, 5)
        self.assertEqual(Money.from_major("12", "USD").minor_units, 1200)
        self.assertEqual(Money.from_major("12.", "USD").minor_units, 1200)
        self.assertEqual(Money.from_major(".5", "USD").minor_units, 50)
        self.assertEqual(Money.from_major("12.30", "USD").minor_units, 1230)

    def test_zero_jpy_and_kwd(self) -> None:
        self.assertEqual(Money.from_major("1000", "JPY").minor_units, 1000)
        self.assertEqual(Money.from_major("1.234", "KWD").minor_units, 1234)

    def test_signs(self) -> None:
        self.assertEqual(Money.from_major("-1.5", "EUR").minor_units, -150)
        self.assertEqual(Money.from_major("+1.5", "EUR").minor_units, 150)
        self.assertEqual(Money.from_major("-0", "EUR").minor_units, 0)

    def test_int_and_decimal_inputs(self) -> None:
        self.assertEqual(Money.from_major(7, "USD").minor_units, 700)
        self.assertEqual(Money.from_major(-7, "JPY").minor_units, -7)
        self.assertEqual(Money.from_major(Decimal("2.50"), "GBP").minor_units, 250)
        self.assertEqual(Money.from_major(Decimal("1E+2"), "USD").minor_units, 10000)
        self.assertEqual(Money.from_major(Decimal("1E-2"), "USD").minor_units, 1)

    def test_exact_no_float_drift(self) -> None:
        total = total_in_currency(
            [Money.from_major("0.10", "USD")] * 10, "USD"
        )
        self.assertEqual(total.minor_units, 100)

    def test_rejects_float_and_bool(self) -> None:
        for bad in (0.1, 1.0, True, False):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Money.from_major(bad, "USD")  # type: ignore[arg-type]

    def test_rejects_other_types(self) -> None:
        for bad in (None, [1], {"a": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    Money.from_major(bad, "USD")  # type: ignore[arg-type]

    def test_rejects_malformed_strings(self) -> None:
        for bad in ("", "abc", "1,00", "1e3", "1.2.3", " 1", "1 ", "NaN", "Infinity", "--1", "1_000"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Money.from_major(bad, "USD")

    def test_rejects_non_finite_decimal(self) -> None:
        for bad in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Money.from_major(bad, "USD")

    def test_rejects_precision_beyond_minor_unit(self) -> None:
        with self.assertRaises(ValueError):
            Money.from_major("1.234", "USD")
        with self.assertRaises(ValueError):
            Money.from_major("1.5", "JPY")
        with self.assertRaises(ValueError):
            Money.from_major(Decimal("0.0001"), "KWD")
        with self.assertRaises(ValueError):
            Money.from_major(Decimal("1E-3"), "USD")

    def test_trailing_zeros_beyond_minor_unit_are_accepted(self) -> None:
        self.assertEqual(Money.from_major("1.230", "USD").minor_units, 123)
        self.assertEqual(Money.from_major(Decimal("1.2300"), "USD").minor_units, 123)
        self.assertEqual(Money.from_major(Decimal("5.000"), "JPY").minor_units, 5)
        self.assertEqual(Money.from_major(Decimal("0E-10"), "USD").minor_units, 0)

    def test_unknown_currency(self) -> None:
        with self.assertRaises(CurrencyError):
            Money.from_major("1", "XYZ")


class TestToMajorAndStr(unittest.TestCase):
    def test_to_major_exact(self) -> None:
        self.assertEqual(Money(1234, "USD").to_major(), Decimal("12.34"))
        self.assertEqual(Money(5, "USD").to_major(), Decimal("0.05"))
        self.assertEqual(Money(1000, "JPY").to_major(), Decimal("1000"))
        self.assertEqual(Money(-1, "KWD").to_major(), Decimal("-0.001"))

    def test_round_trip(self) -> None:
        for text, code in (("12.34", "USD"), ("999", "JPY"), ("0.001", "BHD")):
            with self.subTest(text=text, code=code):
                self.assertEqual(
                    Money.from_major(text, code).to_major(), Decimal(text)
                )

    def test_str_formats_minor_units(self) -> None:
        self.assertEqual(str(Money(1234, "USD")), "12.34 USD")
        self.assertEqual(str(Money(5, "USD")), "0.05 USD")
        self.assertEqual(str(Money(0, "USD")), "0.00 USD")
        self.assertEqual(str(Money(-5, "USD")), "-0.05 USD")
        self.assertEqual(str(Money(1000, "JPY")), "1000 JPY")
        self.assertEqual(str(Money(0, "JPY")), "0 JPY")
        self.assertEqual(str(Money(7, "JPY")), "7 JPY")
        self.assertEqual(str(Money(1, "KWD")), "0.001 KWD")
        self.assertEqual(str(Money(-12345, "CLF")), "-1.2345 CLF")


class TestArithmetic(unittest.TestCase):
    def test_add_and_sub_same_currency(self) -> None:
        a = Money(150, "USD")
        b = Money(75, "USD")
        self.assertEqual(a + b, Money(225, "USD"))
        self.assertEqual(a - b, Money(75, "USD"))
        self.assertEqual(b - a, Money(-75, "USD"))

    def test_negate(self) -> None:
        self.assertEqual(-Money(5, "EUR"), Money(-5, "EUR"))
        self.assertEqual(-Money(0, "EUR"), Money(0, "EUR"))

    def test_multiply_by_int(self) -> None:
        self.assertEqual(Money(150, "USD") * 3, Money(450, "USD"))
        self.assertEqual(3 * Money(150, "USD"), Money(450, "USD"))
        self.assertEqual(Money(150, "USD") * 0, Money(0, "USD"))
        self.assertEqual(Money(150, "USD") * -2, Money(-300, "USD"))

    def test_cross_currency_add_sub_raise(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") + Money(1, "EUR")
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") - Money(1, "JPY")

    def test_cross_currency_comparison_raises(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") < Money(2, "EUR")
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") >= Money(2, "EUR")

    def test_cross_currency_equality_is_false(self) -> None:
        self.assertNotEqual(Money(100, "USD"), Money(100, "EUR"))

    def test_non_money_operands_raise_type_error(self) -> None:
        m = Money(1, "USD")
        for op in (
            lambda: m + 1,
            lambda: m - 1,
            lambda: 1 + m,
            lambda: m + 1.5,
            lambda: m < 1,
            lambda: m * Money(1, "USD"),
            lambda: m * 1.5,
            lambda: m * True,
            lambda: m * "2",
        ):
            with self.assertRaises(TypeError):
                op()

    def test_ordering(self) -> None:
        self.assertLess(Money(1, "USD"), Money(2, "USD"))
        self.assertGreater(Money(3, "USD"), Money(2, "USD"))
        self.assertLessEqual(Money(2, "USD"), Money(2, "USD"))
        self.assertGreaterEqual(Money(2, "USD"), Money(2, "USD"))
        self.assertEqual(sorted([Money(3, "EUR"), Money(1, "EUR")]),
                         [Money(1, "EUR"), Money(3, "EUR")])

    def test_arithmetic_returns_new_instances(self) -> None:
        a = Money(10, "USD")
        b = a + Money(5, "USD")
        self.assertEqual(a, Money(10, "USD"))
        self.assertEqual(b, Money(15, "USD"))


class TestTotalInCurrency(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(total_in_currency([], "JPY"), Money(0, "JPY"))

    def test_sums_amounts(self) -> None:
        amounts = [Money(100, "USD"), Money(250, "USD"), Money(-50, "USD")]
        self.assertEqual(total_in_currency(amounts, "USD"), Money(300, "USD"))

    def test_accepts_generator(self) -> None:
        gen = (Money(i, "EUR") for i in range(1, 4))
        self.assertEqual(total_in_currency(gen, "EUR"), Money(6, "EUR"))

    def test_mismatched_element_raises(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            total_in_currency([Money(1, "USD"), Money(1, "EUR")], "USD")

    def test_wrong_target_currency_raises(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            total_in_currency([Money(1, "USD")], "EUR")

    def test_non_money_element_raises(self) -> None:
        with self.assertRaises(TypeError):
            total_in_currency([Money(1, "USD"), 5], "USD")  # type: ignore[list-item]

    def test_unknown_target_currency_raises(self) -> None:
        with self.assertRaises(CurrencyError):
            total_in_currency([], "ZZZ")


if __name__ == "__main__":
    unittest.main()
