import unittest
from decimal import Decimal

from repo_ready.currency_minor_unit_ledger_m23p1 import (
    CurrencyMismatchError,
    Money,
    minor_unit_exponent,
    sum_money,
    supported_currencies,
)


class TestMinorUnitExponent(unittest.TestCase):
    def test_common_exponents(self) -> None:
        self.assertEqual(minor_unit_exponent("USD"), 2)
        self.assertEqual(minor_unit_exponent("EUR"), 2)
        self.assertEqual(minor_unit_exponent("JPY"), 0)
        self.assertEqual(minor_unit_exponent("KRW"), 0)
        self.assertEqual(minor_unit_exponent("KWD"), 3)
        self.assertEqual(minor_unit_exponent("BHD"), 3)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            minor_unit_exponent(840)  # type: ignore[arg-type]

    def test_rejects_malformed_codes(self) -> None:
        for code in ("", "US", "USDX", "usd", "US1", "ÜSD", " USD"):
            with self.subTest(code=code):
                with self.assertRaises(ValueError):
                    minor_unit_exponent(code)

    def test_rejects_unsupported_code(self) -> None:
        with self.assertRaises(ValueError):
            minor_unit_exponent("XXX")
        with self.assertRaises(ValueError):
            minor_unit_exponent("ZZZ")

    def test_supported_currencies_sorted_and_consistent(self) -> None:
        codes = supported_currencies()
        self.assertEqual(list(codes), sorted(codes))
        self.assertIn("USD", codes)
        self.assertEqual(len(codes), len(set(codes)))
        for code in codes:
            self.assertIsInstance(minor_unit_exponent(code), int)


class TestMoneyConstruction(unittest.TestCase):
    def test_from_minor_stores_integer(self) -> None:
        m = Money.from_minor(1234, "USD")
        self.assertEqual(m.amount_minor, 1234)
        self.assertEqual(m.currency, "USD")

    def test_direct_constructor_matches_from_minor(self) -> None:
        self.assertEqual(Money(1234, "USD"), Money.from_minor(1234, "USD"))

    def test_from_decimal_string_two_places(self) -> None:
        self.assertEqual(Money.from_decimal("12.34", "USD").amount_minor, 1234)
        self.assertEqual(Money.from_decimal("12.3", "USD").amount_minor, 1230)
        self.assertEqual(Money.from_decimal("0.05", "EUR").amount_minor, 5)

    def test_from_decimal_zero_exponent(self) -> None:
        self.assertEqual(Money.from_decimal("500", "JPY").amount_minor, 500)
        with self.assertRaises(ValueError):
            Money.from_decimal("500.5", "JPY")

    def test_from_decimal_three_places(self) -> None:
        self.assertEqual(Money.from_decimal("1.234", "KWD").amount_minor, 1234)
        with self.assertRaises(ValueError):
            Money.from_decimal("1.2345", "KWD")

    def test_from_decimal_accepts_int_and_decimal(self) -> None:
        self.assertEqual(Money.from_decimal(7, "USD").amount_minor, 700)
        self.assertEqual(Money.from_decimal(Decimal("7.50"), "USD").amount_minor, 750)

    def test_from_decimal_accepts_scientific_notation(self) -> None:
        self.assertEqual(Money.from_decimal("1.5E+1", "USD").amount_minor, 1500)
        self.assertEqual(Money.from_decimal("15E-1", "USD").amount_minor, 150)

    def test_from_decimal_rejects_excess_precision_without_rounding(self) -> None:
        with self.assertRaises(ValueError):
            Money.from_decimal("0.005", "USD")
        with self.assertRaises(ValueError):
            Money.from_decimal("1.999", "EUR")

    def test_from_decimal_negative_values(self) -> None:
        self.assertEqual(Money.from_decimal("-0.01", "USD").amount_minor, -1)
        self.assertEqual(Money.from_decimal("-3", "JPY").amount_minor, -3)

    def test_from_decimal_negative_zero_is_zero(self) -> None:
        self.assertEqual(Money.from_decimal("-0.00", "USD").amount_minor, 0)

    def test_from_decimal_rejects_floats(self) -> None:
        with self.assertRaises(TypeError):
            Money.from_decimal(12.34, "USD")  # type: ignore[arg-type]

    def test_from_decimal_rejects_bools(self) -> None:
        with self.assertRaises(TypeError):
            Money.from_decimal(True, "USD")  # type: ignore[arg-type]

    def test_from_decimal_rejects_non_finite(self) -> None:
        for raw in ("NaN", "sNaN", "Infinity", "-Infinity"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    Money.from_decimal(raw, "USD")

    def test_from_decimal_rejects_garbage_string(self) -> None:
        for raw in ("", "abc", "12.3.4", "1,000"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    Money.from_decimal(raw, "USD")

    def test_from_decimal_rejects_unknown_currency(self) -> None:
        with self.assertRaises(ValueError):
            Money.from_decimal("1", "XXX")

    def test_rejects_float_minor_amount(self) -> None:
        with self.assertRaises(TypeError):
            Money(12.0, "USD")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Money.from_minor(True, "USD")  # type: ignore[arg-type]

    def test_rejects_bad_currency_on_construction(self) -> None:
        with self.assertRaises(ValueError):
            Money(1, "usd")
        with self.assertRaises(TypeError):
            Money(1, None)  # type: ignore[arg-type]

    def test_is_immutable(self) -> None:
        m = Money(1, "USD")
        with self.assertRaises(AttributeError):
            m.amount_minor = 2  # type: ignore[misc]

    def test_equality_and_hashing_by_value_and_currency(self) -> None:
        self.assertEqual(Money(100, "USD"), Money(100, "USD"))
        self.assertNotEqual(Money(100, "USD"), Money(100, "EUR"))
        self.assertEqual(len({Money(100, "USD"), Money(100, "USD")}), 1)


class TestMoneyFormatting(unittest.TestCase):
    def test_to_decimal_exact(self) -> None:
        self.assertEqual(Money(1230, "USD").to_decimal(), Decimal("12.30"))
        self.assertEqual(Money(1234, "KWD").to_decimal(), Decimal("1.234"))
        self.assertEqual(Money(500, "JPY").to_decimal(), Decimal("500"))

    def test_format_two_places(self) -> None:
        self.assertEqual(Money(1234, "USD").format(), "12.34 USD")
        self.assertEqual(Money(5, "USD").format(), "0.05 USD")
        self.assertEqual(Money(0, "USD").format(), "0.00 USD")

    def test_format_zero_exponent(self) -> None:
        self.assertEqual(Money(500, "JPY").format(), "500 JPY")
        self.assertEqual(Money(0, "JPY").format(), "0 JPY")

    def test_format_three_places(self) -> None:
        self.assertEqual(Money(5, "KWD").format(), "0.005 KWD")

    def test_format_negative(self) -> None:
        self.assertEqual(Money(-1, "USD").format(), "-0.01 USD")
        self.assertEqual(Money(-1234, "USD").format(), "-12.34 USD")

    def test_round_trip_through_decimal(self) -> None:
        for minor, code in ((0, "USD"), (7, "EUR"), (99999, "KWD"), (-42, "JPY")):
            with self.subTest(minor=minor, code=code):
                m = Money(minor, code)
                self.assertEqual(Money.from_decimal(m.to_decimal(), code), m)

    def test_format_is_deterministic(self) -> None:
        m = Money(123456789, "USD")
        self.assertEqual(m.format(), m.format())
        self.assertEqual(m.format(), "1234567.89 USD")


class TestMoneyArithmetic(unittest.TestCase):
    def test_add_same_currency(self) -> None:
        total = Money(150, "USD") + Money(275, "USD")
        self.assertEqual(total, Money(425, "USD"))

    def test_subtract_same_currency_can_go_negative(self) -> None:
        self.assertEqual(Money(100, "EUR") - Money(250, "EUR"), Money(-150, "EUR"))

    def test_negate(self) -> None:
        self.assertEqual(-Money(7, "GBP"), Money(-7, "GBP"))
        self.assertEqual(-Money(0, "GBP"), Money(0, "GBP"))

    def test_multiply_by_int(self) -> None:
        self.assertEqual(Money(250, "USD") * 3, Money(750, "USD"))
        self.assertEqual(3 * Money(250, "USD"), Money(750, "USD"))
        self.assertEqual(Money(250, "USD") * -2, Money(-500, "USD"))

    def test_multiply_rejects_non_int(self) -> None:
        with self.assertRaises(TypeError):
            Money(250, "USD") * 1.5  # type: ignore[operator]
        with self.assertRaises(TypeError):
            Money(250, "USD") * True  # type: ignore[operator]
        with self.assertRaises(TypeError):
            Money(250, "USD") * Money(2, "USD")  # type: ignore[operator]

    def test_add_rejects_cross_currency(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(100, "USD") + Money(100, "EUR")

    def test_subtract_rejects_cross_currency(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(100, "JPY") - Money(100, "USD")

    def test_mismatch_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(CurrencyMismatchError, ValueError))

    def test_add_rejects_non_money(self) -> None:
        with self.assertRaises(TypeError):
            Money(100, "USD") + 100  # type: ignore[operator]
        with self.assertRaises(TypeError):
            Money(100, "USD") - "1"  # type: ignore[operator]

    def test_operations_do_not_mutate_operands(self) -> None:
        a = Money(100, "USD")
        b = Money(50, "USD")
        _ = a + b
        _ = a - b
        self.assertEqual(a, Money(100, "USD"))
        self.assertEqual(b, Money(50, "USD"))

    def test_zero_exponent_currency_arithmetic_exact(self) -> None:
        self.assertEqual(Money(1, "JPY") + Money(2, "JPY"), Money(3, "JPY"))

    def test_three_place_currency_arithmetic_exact(self) -> None:
        total = Money.from_decimal("0.001", "KWD") + Money.from_decimal("0.002", "KWD")
        self.assertEqual(total.format(), "0.003 KWD")


class TestMoneyOrdering(unittest.TestCase):
    def test_ordering_same_currency(self) -> None:
        small, big = Money(1, "USD"), Money(2, "USD")
        self.assertLess(small, big)
        self.assertLessEqual(small, small)
        self.assertGreater(big, small)
        self.assertGreaterEqual(big, big)
        self.assertFalse(big < small)

    def test_ordering_rejects_cross_currency(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") < Money(1, "EUR")  # noqa: B015
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") >= Money(1, "EUR")  # noqa: B015

    def test_equal_across_currencies_is_not_equal(self) -> None:
        self.assertNotEqual(Money(100, "USD"), Money(100, "EUR"))


class TestSumMoney(unittest.TestCase):
    def test_sums_values(self) -> None:
        values = [Money(100, "USD"), Money(250, "USD"), Money(-50, "USD")]
        self.assertEqual(sum_money(values, "USD"), Money(300, "USD"))

    def test_empty_is_zero_in_requested_currency(self) -> None:
        self.assertEqual(sum_money([], "EUR"), Money(0, "EUR"))

    def test_accepts_generator(self) -> None:
        total = sum_money((Money(i, "JPY") for i in range(1, 4)), "JPY")
        self.assertEqual(total, Money(6, "JPY"))

    def test_rejects_mixed_currency(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            sum_money([Money(100, "USD"), Money(100, "EUR")], "USD")

    def test_rejects_value_in_other_currency_than_requested(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            sum_money([Money(100, "EUR")], "USD")

    def test_rejects_non_money_items(self) -> None:
        with self.assertRaises(TypeError):
            sum_money([Money(1, "USD"), 1], "USD")  # type: ignore[list-item]

    def test_rejects_unknown_currency(self) -> None:
        with self.assertRaises(ValueError):
            sum_money([], "XXX")


if __name__ == "__main__":
    unittest.main()
