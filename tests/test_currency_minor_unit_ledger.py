import unittest
from decimal import Decimal

from repo_ready.currency_minor_unit_ledger import (
    CURRENCY_MINOR_UNITS,
    CurrencyMismatchError,
    InvalidAmountError,
    MinorUnitLedger,
    Money,
    MoneyError,
    UnknownCurrencyError,
    minor_unit_exponent,
)


class MinorUnitExponentTests(unittest.TestCase):
    def test_known_exponents(self) -> None:
        self.assertEqual(minor_unit_exponent("USD"), 2)
        self.assertEqual(minor_unit_exponent("JPY"), 0)
        self.assertEqual(minor_unit_exponent("BHD"), 3)
        self.assertEqual(minor_unit_exponent("CLF"), 4)

    def test_table_has_only_valid_codes(self) -> None:
        for code, exponent in CURRENCY_MINOR_UNITS.items():
            self.assertRegex(code, r"^[A-Z]{3}$")
            self.assertIn(exponent, (0, 2, 3, 4))

    def test_lowercase_unknown_and_malformed_codes_rejected(self) -> None:
        for code in ("usd", "US", "USDX", "", "U5D", "EURO", " USD"):
            with self.subTest(code=code):
                with self.assertRaises(UnknownCurrencyError):
                    minor_unit_exponent(code)

    def test_unsupported_but_wellformed_code_rejected(self) -> None:
        with self.assertRaises(UnknownCurrencyError):
            minor_unit_exponent("ZZZ")

    def test_non_string_currency_is_type_error(self) -> None:
        for value in (None, 840, b"USD"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    minor_unit_exponent(value)  # type: ignore[arg-type]

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(UnknownCurrencyError, MoneyError))
        self.assertTrue(issubclass(CurrencyMismatchError, MoneyError))
        self.assertTrue(issubclass(InvalidAmountError, MoneyError))
        self.assertTrue(issubclass(MoneyError, ValueError))


class MoneyConstructionTests(unittest.TestCase):
    def test_direct_construction_and_from_minor(self) -> None:
        self.assertEqual(Money(1234, "USD"), Money.from_minor(1234, "USD"))
        self.assertEqual(Money.from_minor(-5, "EUR").minor_units, -5)

    def test_money_is_frozen(self) -> None:
        money = Money(1, "USD")
        with self.assertRaises(AttributeError):
            money.minor_units = 2  # type: ignore[misc]

    def test_non_int_minor_units_rejected(self) -> None:
        for value in (1.0, "1", Decimal("1"), None, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    Money(value, "USD")  # type: ignore[arg-type]

    def test_unknown_currency_rejected_on_construction(self) -> None:
        with self.assertRaises(UnknownCurrencyError):
            Money(1, "usd")

    def test_from_major_str_two_decimals(self) -> None:
        self.assertEqual(Money.from_major("12.34", "USD").minor_units, 1234)
        self.assertEqual(Money.from_major("12.3", "USD").minor_units, 1230)
        self.assertEqual(Money.from_major("12", "USD").minor_units, 1200)
        self.assertEqual(Money.from_major("0.05", "USD").minor_units, 5)

    def test_from_major_str_signs(self) -> None:
        self.assertEqual(Money.from_major("-0.05", "USD").minor_units, -5)
        self.assertEqual(Money.from_major("+1.00", "USD").minor_units, 100)
        self.assertEqual(Money.from_major("-0", "USD").minor_units, 0)

    def test_from_major_zero_decimal_currency(self) -> None:
        self.assertEqual(Money.from_major("1500", "JPY").minor_units, 1500)
        self.assertEqual(Money.from_major("1500.0", "JPY").minor_units, 1500)
        with self.assertRaises(InvalidAmountError):
            Money.from_major("1500.5", "JPY")

    def test_from_major_three_and_four_decimals(self) -> None:
        self.assertEqual(Money.from_major("1.234", "BHD").minor_units, 1234)
        self.assertEqual(Money.from_major("1.2345", "CLF").minor_units, 12345)
        with self.assertRaises(InvalidAmountError):
            Money.from_major("1.2345", "BHD")

    def test_from_major_int_and_decimal(self) -> None:
        self.assertEqual(Money.from_major(7, "USD").minor_units, 700)
        self.assertEqual(Money.from_major(Decimal("7.25"), "USD").minor_units, 725)
        self.assertEqual(Money.from_major(Decimal("7.2500"), "USD").minor_units, 725)
        self.assertEqual(Money.from_major(Decimal("1E+2"), "USD").minor_units, 10000)
        self.assertEqual(Money.from_major(Decimal("1.5E+1"), "USD").minor_units, 1500)

    def test_from_major_large_values_are_exact(self) -> None:
        big = "123456789012345678901234567890.12"
        self.assertEqual(
            Money.from_major(big, "USD").minor_units,
            12345678901234567890123456789012,
        )

    def test_from_major_rejects_inexact_decimal_without_rounding(self) -> None:
        for value in ("0.001", "0.005", "1.999"):
            with self.subTest(value=value):
                with self.assertRaises(InvalidAmountError):
                    Money.from_major(value, "USD")
        with self.assertRaises(InvalidAmountError):
            Money.from_major(Decimal("0.005"), "USD")

    def test_from_major_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            Money.from_major(1.5, "USD")  # type: ignore[arg-type]

    def test_from_major_rejects_bool_and_other_types(self) -> None:
        for value in (True, False, None, [1], b"1.00"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    Money.from_major(value, "USD")  # type: ignore[arg-type]

    def test_from_major_rejects_malformed_strings(self) -> None:
        for value in ("", " 1.00", "1.00 ", "1,00", "1e3", "abc", "1.", ".5", "--1", "NaN", "inf", "1_000"):
            with self.subTest(value=value):
                with self.assertRaises(InvalidAmountError):
                    Money.from_major(value, "USD")

    def test_from_major_rejects_non_finite_decimal(self) -> None:
        for value in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
            with self.subTest(value=value):
                with self.assertRaises(InvalidAmountError):
                    Money.from_major(value, "USD")

    def test_from_major_validates_currency(self) -> None:
        with self.assertRaises(UnknownCurrencyError):
            Money.from_major("1.00", "XYZ")


class MoneyFormattingTests(unittest.TestCase):
    def test_to_major_string_two_decimals(self) -> None:
        self.assertEqual(Money(1234, "USD").to_major_string(), "12.34")
        self.assertEqual(Money(5, "USD").to_major_string(), "0.05")
        self.assertEqual(Money(0, "USD").to_major_string(), "0.00")
        self.assertEqual(Money(100, "USD").to_major_string(), "1.00")

    def test_to_major_string_negative(self) -> None:
        self.assertEqual(Money(-5, "USD").to_major_string(), "-0.05")
        self.assertEqual(Money(-1234, "EUR").to_major_string(), "-12.34")

    def test_to_major_string_zero_and_three_four_decimals(self) -> None:
        self.assertEqual(Money(1500, "JPY").to_major_string(), "1500")
        self.assertEqual(Money(-7, "JPY").to_major_string(), "-7")
        self.assertEqual(Money(1, "BHD").to_major_string(), "0.001")
        self.assertEqual(Money(12345, "CLF").to_major_string(), "1.2345")

    def test_round_trip_through_major_string(self) -> None:
        for code, units in (("USD", 99), ("JPY", 42), ("KWD", 1000), ("CLF", -3)):
            with self.subTest(code=code, units=units):
                money = Money(units, code)
                self.assertEqual(Money.from_major(money.to_major_string(), code), money)


class MoneyArithmeticTests(unittest.TestCase):
    def test_add_and_subtract_same_currency(self) -> None:
        self.assertEqual(Money(150, "USD") + Money(275, "USD"), Money(425, "USD"))
        self.assertEqual(Money(150, "USD") - Money(275, "USD"), Money(-125, "USD"))

    def test_add_with_zero_and_negative(self) -> None:
        self.assertEqual(Money(0, "EUR") + Money(9, "EUR"), Money(9, "EUR"))
        self.assertEqual(Money(5, "EUR") + Money(-5, "EUR"), Money(0, "EUR"))

    def test_cross_currency_add_and_subtract_rejected(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(100, "USD") + Money(100, "EUR")
        with self.assertRaises(CurrencyMismatchError):
            Money(100, "USD") - Money(100, "EUR")

    def test_same_units_different_exponent_still_mismatch(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "JPY") + Money(1, "USD")

    def test_add_non_money_is_type_error(self) -> None:
        for value in (1, 1.0, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    Money(1, "USD") + value  # type: ignore[operator]
                with self.assertRaises(TypeError):
                    Money(1, "USD") - value  # type: ignore[operator]

    def test_multiply_by_int(self) -> None:
        self.assertEqual(Money(250, "USD") * 3, Money(750, "USD"))
        self.assertEqual(3 * Money(250, "USD"), Money(750, "USD"))
        self.assertEqual(Money(250, "USD") * 0, Money(0, "USD"))
        self.assertEqual(Money(250, "USD") * -2, Money(-500, "USD"))

    def test_multiply_rejects_float_bool_and_money(self) -> None:
        for factor in (1.5, True, Decimal("2"), "2", Money(1, "USD")):
            with self.subTest(factor=factor):
                with self.assertRaises(TypeError):
                    Money(250, "USD") * factor  # type: ignore[operator]

    def test_negate(self) -> None:
        self.assertEqual(-Money(5, "USD"), Money(-5, "USD"))
        self.assertEqual(-Money(0, "USD"), Money(0, "USD"))

    def test_ordering_same_currency(self) -> None:
        small, large = Money(1, "USD"), Money(2, "USD")
        self.assertTrue(small < large)
        self.assertTrue(small <= large)
        self.assertTrue(large > small)
        self.assertTrue(large >= small)
        self.assertTrue(small <= Money(1, "USD"))
        self.assertFalse(small < Money(1, "USD"))

    def test_ordering_cross_currency_rejected(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") < Money(1, "EUR")
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") >= Money(1, "EUR")

    def test_ordering_non_money_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Money(1, "USD") < 1  # type: ignore[operator]

    def test_equality_distinguishes_currency(self) -> None:
        self.assertNotEqual(Money(100, "USD"), Money(100, "EUR"))
        self.assertNotEqual(Money(100, "USD"), 100)
        self.assertEqual(Money(100, "USD"), Money(100, "USD"))

    def test_hashable_and_usable_in_sets(self) -> None:
        self.assertEqual(len({Money(1, "USD"), Money(1, "USD"), Money(1, "EUR")}), 2)


class MinorUnitLedgerTests(unittest.TestCase):
    def test_empty_ledger_balance_is_zero(self) -> None:
        ledger = MinorUnitLedger()
        self.assertEqual(ledger.balance("USD"), Money(0, "USD"))
        self.assertEqual(ledger.currencies(), ())

    def test_post_accumulates_per_currency(self) -> None:
        ledger = MinorUnitLedger()
        self.assertEqual(ledger.post(Money(1000, "USD")), Money(1000, "USD"))
        self.assertEqual(ledger.post(Money(-250, "USD")), Money(750, "USD"))
        self.assertEqual(ledger.post(Money(500, "JPY")), Money(500, "JPY"))
        self.assertEqual(ledger.balance("USD"), Money(750, "USD"))
        self.assertEqual(ledger.balance("JPY"), Money(500, "JPY"))

    def test_currencies_are_sorted_and_independent(self) -> None:
        ledger = MinorUnitLedger()
        ledger.post(Money(1, "EUR"))
        ledger.post(Money(1, "BHD"))
        ledger.post(Money(1, "USD"))
        self.assertEqual(ledger.currencies(), ("BHD", "EUR", "USD"))

    def test_balance_for_unposted_currency_is_zero_and_not_recorded(self) -> None:
        ledger = MinorUnitLedger()
        ledger.post(Money(5, "USD"))
        self.assertEqual(ledger.balance("GBP"), Money(0, "GBP"))
        self.assertEqual(ledger.currencies(), ("USD",))

    def test_balance_validates_currency(self) -> None:
        ledger = MinorUnitLedger()
        with self.assertRaises(UnknownCurrencyError):
            ledger.balance("usd")
        with self.assertRaises(TypeError):
            ledger.balance(840)  # type: ignore[arg-type]

    def test_post_rejects_non_money(self) -> None:
        ledger = MinorUnitLedger()
        for value in (100, 1.0, "1.00", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    ledger.post(value)  # type: ignore[arg-type]
        self.assertEqual(ledger.currencies(), ())

    def test_post_from_major_helper_round_trip(self) -> None:
        ledger = MinorUnitLedger()
        ledger.post(Money.from_major("10.10", "USD"))
        ledger.post(Money.from_major("0.90", "USD"))
        self.assertEqual(ledger.balance("USD").to_major_string(), "11.00")


if __name__ == "__main__":
    unittest.main()
