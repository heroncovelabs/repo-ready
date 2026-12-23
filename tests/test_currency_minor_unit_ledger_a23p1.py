import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal

from repo_ready.currency_minor_unit_ledger_a23p1 import (
    MINOR_UNITS,
    CurrencyMismatchError,
    Money,
    MoneyError,
    minor_unit_exponent,
    total,
)


class TestMinorUnitExponent(unittest.TestCase):
    def test_known_exponents(self) -> None:
        self.assertEqual(minor_unit_exponent("USD"), 2)
        self.assertEqual(minor_unit_exponent("JPY"), 0)
        self.assertEqual(minor_unit_exponent("KWD"), 3)

    def test_table_has_only_valid_exponents(self) -> None:
        self.assertTrue(all(exp in (0, 2, 3) for exp in MINOR_UNITS.values()))

    def test_rejects_malformed_codes(self) -> None:
        for bad in ("usd", "US", "USDX", "", "U1D", " USD", None, 840):
            with self.subTest(code=bad), self.assertRaises(MoneyError):
                minor_unit_exponent(bad)  # type: ignore[arg-type]

    def test_rejects_unknown_code(self) -> None:
        with self.assertRaises(MoneyError):
            minor_unit_exponent("ZZZ")


class TestMoneyConstruction(unittest.TestCase):
    def test_direct_minor_units(self) -> None:
        money = Money(1050, "USD")
        self.assertEqual(money.minor, 1050)
        self.assertEqual(money.currency, "USD")
        self.assertEqual(money.exponent, 2)

    def test_zero(self) -> None:
        self.assertEqual(Money.zero("EUR"), Money(0, "EUR"))

    def test_rejects_non_int_minor(self) -> None:
        for bad in (10.0, "10", True, None, Decimal("1")):
            with self.subTest(minor=bad), self.assertRaises(MoneyError):
                Money(bad, "USD")  # type: ignore[arg-type]

    def test_rejects_bad_currency(self) -> None:
        with self.assertRaises(MoneyError):
            Money(1, "XXX")

    def test_is_frozen(self) -> None:
        money = Money(1, "USD")
        with self.assertRaises(FrozenInstanceError):
            money.minor = 2  # type: ignore[misc]

    def test_from_major_int(self) -> None:
        self.assertEqual(Money.from_major(12, "USD"), Money(1200, "USD"))
        self.assertEqual(Money.from_major(-3, "JPY"), Money(-3, "JPY"))
        self.assertEqual(Money.from_major(2, "KWD"), Money(2000, "KWD"))

    def test_from_major_string_exact(self) -> None:
        self.assertEqual(Money.from_major("12.34", "USD"), Money(1234, "USD"))
        self.assertEqual(Money.from_major(" -0.05 ", "USD"), Money(-5, "USD"))
        self.assertEqual(Money.from_major(".5", "EUR"), Money(50, "EUR"))
        self.assertEqual(Money.from_major("7.", "EUR"), Money(700, "EUR"))
        self.assertEqual(Money.from_major("+1.2", "GBP"), Money(120, "GBP"))

    def test_from_major_string_three_digit_currency(self) -> None:
        self.assertEqual(Money.from_major("1.234", "KWD"), Money(1234, "KWD"))

    def test_from_major_trailing_zeros_allowed(self) -> None:
        self.assertEqual(Money.from_major("1.500", "USD"), Money(150, "USD"))
        self.assertEqual(Money.from_major(Decimal("2.00"), "USD"), Money(200, "USD"))

    def test_from_major_decimal(self) -> None:
        self.assertEqual(Money.from_major(Decimal("0.01"), "USD"), Money(1, "USD"))
        self.assertEqual(Money.from_major(Decimal("1E+2"), "USD"), Money(10000, "USD"))

    def test_from_major_rejects_excess_precision(self) -> None:
        for bad in ("1.001", "0.1234"):
            with self.subTest(amount=bad), self.assertRaises(MoneyError):
                Money.from_major(bad, "USD")
        with self.assertRaises(MoneyError):
            Money.from_major(Decimal("5.5"), "JPY")

    def test_from_major_rejects_malformed_strings(self) -> None:
        for bad in ("", "abc", "1,000", "1e3", "NaN", "Infinity", "--1", "1.2.3", " "):
            with self.subTest(amount=bad), self.assertRaises(MoneyError):
                Money.from_major(bad, "USD")

    def test_from_major_rejects_float_bool_and_other_types(self) -> None:
        for bad in (1.5, True, None, [1]):
            with self.subTest(amount=bad), self.assertRaises(MoneyError):
                Money.from_major(bad, "USD")  # type: ignore[arg-type]

    def test_from_major_rejects_non_finite_decimal(self) -> None:
        for bad in (Decimal("NaN"), Decimal("Infinity")):
            with self.subTest(amount=bad), self.assertRaises(MoneyError):
                Money.from_major(bad, "USD")


class TestMoneyFormatting(unittest.TestCase):
    def test_two_digit_currency(self) -> None:
        self.assertEqual(Money(1234, "USD").to_major_string(), "12.34")
        self.assertEqual(Money(5, "USD").to_major_string(), "0.05")
        self.assertEqual(Money(-5, "USD").to_major_string(), "-0.05")
        self.assertEqual(Money(0, "EUR").to_major_string(), "0.00")

    def test_zero_digit_currency(self) -> None:
        self.assertEqual(Money(1000, "JPY").to_major_string(), "1000")
        self.assertEqual(Money(-7, "KRW").to_major_string(), "-7")

    def test_three_digit_currency(self) -> None:
        self.assertEqual(Money(1, "KWD").to_major_string(), "0.001")
        self.assertEqual(Money(-12345, "BHD").to_major_string(), "-12.345")

    def test_round_trip(self) -> None:
        for text in ("0.00", "19.99", "-0.01", "1000000.10"):
            with self.subTest(text=text):
                self.assertEqual(Money.from_major(text, "USD").to_major_string(), text)


class TestMoneyArithmetic(unittest.TestCase):
    def test_add_and_subtract_same_currency(self) -> None:
        self.assertEqual(Money(150, "USD") + Money(275, "USD"), Money(425, "USD"))
        self.assertEqual(Money(150, "USD") - Money(275, "USD"), Money(-125, "USD"))

    def test_negate_and_multiply(self) -> None:
        self.assertEqual(-Money(150, "EUR"), Money(-150, "EUR"))
        self.assertEqual(Money(150, "EUR") * 3, Money(450, "EUR"))
        self.assertEqual(3 * Money(150, "EUR"), Money(450, "EUR"))
        self.assertEqual(Money(150, "EUR") * -2, Money(-300, "EUR"))

    def test_multiply_rejects_non_int(self) -> None:
        for bad in (1.5, True, "2", Money(1, "USD")):
            with self.subTest(factor=bad), self.assertRaises(TypeError):
                Money(1, "USD") * bad  # type: ignore[operator]

    def test_add_rejects_cross_currency(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(100, "USD") + Money(100, "EUR")

    def test_subtract_rejects_cross_currency(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(100, "JPY") - Money(100, "KRW")

    def test_mismatch_is_a_money_error(self) -> None:
        self.assertTrue(issubclass(CurrencyMismatchError, MoneyError))

    def test_add_rejects_non_money(self) -> None:
        with self.assertRaises(TypeError):
            Money(100, "USD") + 100  # type: ignore[operator]

    def test_same_amount_different_currency_not_equal(self) -> None:
        self.assertNotEqual(Money(100, "USD"), Money(100, "EUR"))

    def test_ordering_same_currency(self) -> None:
        small, big = Money(1, "USD"), Money(2, "USD")
        self.assertTrue(small < big)
        self.assertTrue(small <= small)
        self.assertTrue(big > small)
        self.assertTrue(big >= big)
        self.assertFalse(big < small)

    def test_ordering_rejects_cross_currency(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") < Money(1, "GBP")  # noqa: B015
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") >= Money(1, "GBP")  # noqa: B015

    def test_ordering_rejects_non_money(self) -> None:
        with self.assertRaises(TypeError):
            Money(1, "USD") < 2  # type: ignore[operator]


class TestTotal(unittest.TestCase):
    def test_sums_same_currency(self) -> None:
        amounts = [Money(100, "USD"), Money(250, "USD"), Money(-50, "USD")]
        self.assertEqual(total(amounts, "USD"), Money(300, "USD"))

    def test_empty_gives_zero(self) -> None:
        self.assertEqual(total([], "JPY"), Money(0, "JPY"))

    def test_generator_input(self) -> None:
        gen = (Money(n, "EUR") for n in (1, 2, 3))
        self.assertEqual(total(gen, "EUR"), Money(6, "EUR"))

    def test_rejects_other_currency_item(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            total([Money(1, "USD"), Money(1, "EUR")], "USD")

    def test_rejects_item_mismatching_requested_currency(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            total([Money(1, "EUR")], "USD")

    def test_rejects_non_money_items(self) -> None:
        with self.assertRaises(MoneyError):
            total([Money(1, "USD"), 2], "USD")  # type: ignore[list-item]

    def test_rejects_bad_currency(self) -> None:
        with self.assertRaises(MoneyError):
            total([], "usd")


if __name__ == "__main__":
    unittest.main()
