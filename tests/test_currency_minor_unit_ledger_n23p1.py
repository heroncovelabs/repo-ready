import dataclasses
import unittest

from repo_ready.currency_minor_unit_ledger_n23p1 import (
    CURRENCY_EXPONENTS,
    CurrencyMismatchError,
    Ledger,
    Money,
    format_money,
    minor_unit_exponent,
    parse_money,
    sum_money,
    zero,
)


class TestMinorUnitExponent(unittest.TestCase):
    def test_known_exponents(self) -> None:
        self.assertEqual(minor_unit_exponent("USD"), 2)
        self.assertEqual(minor_unit_exponent("JPY"), 0)
        self.assertEqual(minor_unit_exponent("KWD"), 3)
        self.assertEqual(minor_unit_exponent("CLF"), 4)

    def test_unknown_code_rejected(self) -> None:
        for code in ("XYZ", "usd", "", "US"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                minor_unit_exponent(code)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            minor_unit_exponent(840)  # type: ignore[arg-type]

    def test_table_is_read_only(self) -> None:
        with self.assertRaises(TypeError):
            CURRENCY_EXPONENTS["USD"] = 3  # type: ignore[index]


class TestMoneyConstruction(unittest.TestCase):
    def test_valid(self) -> None:
        money = Money(1234, "USD")
        self.assertEqual(money.minor, 1234)
        self.assertEqual(money.currency, "USD")
        self.assertEqual(money.exponent, 2)

    def test_rejects_float_and_bool(self) -> None:
        for bad in (12.5, True, "12", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                Money(bad, "USD")  # type: ignore[arg-type]

    def test_rejects_unknown_currency(self) -> None:
        with self.assertRaises(ValueError):
            Money(1, "ABC")

    def test_is_immutable(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Money(1, "USD").minor = 2  # type: ignore[misc]

    def test_equality_and_hash(self) -> None:
        self.assertEqual(Money(5, "EUR"), Money(5, "EUR"))
        self.assertNotEqual(Money(5, "EUR"), Money(5, "USD"))
        self.assertEqual(len({Money(5, "EUR"), Money(5, "EUR")}), 1)

    def test_zero(self) -> None:
        self.assertEqual(zero("JPY"), Money(0, "JPY"))

    def test_large_amount_is_exact(self) -> None:
        big = Money(10**30 + 1, "USD")
        self.assertEqual((big + Money(1, "USD")).minor, 10**30 + 2)


class TestArithmetic(unittest.TestCase):
    def test_add_and_subtract(self) -> None:
        self.assertEqual(Money(150, "USD") + Money(275, "USD"), Money(425, "USD"))
        self.assertEqual(Money(150, "USD") - Money(275, "USD"), Money(-125, "USD"))

    def test_no_float_drift(self) -> None:
        total = zero("USD")
        for _ in range(10):
            total = total + parse_money("0.10", "USD")
        self.assertEqual(total, Money(100, "USD"))

    def test_negate_and_multiply(self) -> None:
        self.assertEqual(-Money(7, "GBP"), Money(-7, "GBP"))
        self.assertEqual(Money(7, "GBP") * 3, Money(21, "GBP"))
        self.assertEqual(3 * Money(7, "GBP"), Money(21, "GBP"))

    def test_multiply_rejects_non_int(self) -> None:
        for bad in (1.5, True, "2"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                Money(7, "GBP") * bad  # type: ignore[operator]

    def test_cross_currency_add_rejected(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") + Money(1, "EUR")
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") - Money(1, "EUR")

    def test_mismatch_is_value_error(self) -> None:
        self.assertTrue(issubclass(CurrencyMismatchError, ValueError))

    def test_add_non_money_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Money(1, "USD") + 1  # type: ignore[operator]
        with self.assertRaises(TypeError):
            1 - Money(1, "USD")  # type: ignore[operator]

    def test_comparisons(self) -> None:
        small, large = Money(1, "EUR"), Money(2, "EUR")
        self.assertTrue(small < large)
        self.assertTrue(small <= small)
        self.assertTrue(large > small)
        self.assertTrue(large >= large)
        self.assertEqual(sorted([large, small]), [small, large])

    def test_cross_currency_comparison_rejected(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") < Money(2, "EUR")  # noqa: B015
        with self.assertRaises(CurrencyMismatchError):
            Money(1, "USD") >= Money(2, "EUR")  # noqa: B015

    def test_comparison_with_non_money_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Money(1, "USD") < 2  # type: ignore[operator]  # noqa: B015


class TestParseMoney(unittest.TestCase):
    def test_parses_by_exponent(self) -> None:
        cases = [
            ("12.34", "USD", 1234),
            ("12.3", "USD", 1230),
            ("12", "USD", 1200),
            ("0.01", "USD", 1),
            ("-0.05", "USD", -5),
            ("+7", "EUR", 700),
            ("500", "JPY", 500),
            ("1.234", "KWD", 1234),
            ("0.0001", "CLF", 1),
            ("007.50", "USD", 750),
        ]
        for text, code, minor in cases:
            with self.subTest(text=text, code=code):
                self.assertEqual(parse_money(text, code), Money(minor, code))

    def test_excess_precision_rejected(self) -> None:
        for text, code in (("1.234", "USD"), ("1.5", "JPY"), ("1.0", "JPY"), ("1.2345", "KWD")):
            with self.subTest(text=text, code=code), self.assertRaises(ValueError):
                parse_money(text, code)

    def test_malformed_rejected(self) -> None:
        for text in ("", " 1.00", "1.00 ", "1,00", "1.", ".5", "--1", "1e3", "abc", "1.2.3"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_money(text, "USD")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_money(1.25, "USD")  # type: ignore[arg-type]

    def test_unknown_currency_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_money("1.00", "ZZZ")


class TestFormatMoney(unittest.TestCase):
    def test_formats(self) -> None:
        cases = [
            (Money(1234, "USD"), "12.34 USD"),
            (Money(5, "USD"), "0.05 USD"),
            (Money(-5, "USD"), "-0.05 USD"),
            (Money(0, "USD"), "0.00 USD"),
            (Money(500, "JPY"), "500 JPY"),
            (Money(-1, "KWD"), "-0.001 KWD"),
            (Money(12345, "CLF"), "1.2345 CLF"),
        ]
        for money, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(format_money(money), expected)
                self.assertEqual(str(money), expected)

    def test_round_trip(self) -> None:
        for code in sorted(CURRENCY_EXPONENTS):
            for minor in (-100001, -1, 0, 1, 99, 123456789):
                with self.subTest(code=code, minor=minor):
                    money = Money(minor, code)
                    amount, parsed_code = format_money(money).split(" ")
                    self.assertEqual(parse_money(amount, parsed_code), money)

    def test_rejects_non_money(self) -> None:
        with self.assertRaises(TypeError):
            format_money(1234)  # type: ignore[arg-type]


class TestSumMoney(unittest.TestCase):
    def test_sums(self) -> None:
        amounts = [Money(1, "EUR"), Money(2, "EUR"), Money(-4, "EUR")]
        self.assertEqual(sum_money(amounts, "EUR"), Money(-1, "EUR"))

    def test_empty_is_zero(self) -> None:
        self.assertEqual(sum_money([], "JPY"), Money(0, "JPY"))

    def test_mixed_currency_rejected(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            sum_money([Money(1, "EUR"), Money(1, "USD")], "EUR")

    def test_wrong_target_currency_rejected(self) -> None:
        with self.assertRaises(CurrencyMismatchError):
            sum_money([Money(1, "EUR")], "USD")

    def test_non_money_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sum_money([1], "EUR")  # type: ignore[list-item]


class TestLedger(unittest.TestCase):
    def test_post_and_balance(self) -> None:
        ledger = Ledger()
        ledger.post("cash", Money(1000, "USD"))
        ledger.post("cash", Money(-250, "USD"))
        ledger.post("cash", Money(300, "JPY"))
        self.assertEqual(ledger.balance("cash", "USD"), Money(750, "USD"))
        self.assertEqual(ledger.balance("cash", "JPY"), Money(300, "JPY"))

    def test_unused_balance_is_zero(self) -> None:
        self.assertEqual(Ledger().balance("nobody", "EUR"), Money(0, "EUR"))

    def test_balance_unknown_currency_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Ledger().balance("cash", "QQQ")

    def test_balance_invalid_account_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Ledger().balance(None, "EUR")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Ledger().balance("", "EUR")

    def test_balances_sorted_deterministically(self) -> None:
        ledger = Ledger()
        ledger.post("zeta", Money(1, "USD"))
        ledger.post("alpha", Money(2, "USD"))
        ledger.post("alpha", Money(3, "EUR"))
        self.assertEqual(
            ledger.balances(),
            [
                ("alpha", Money(3, "EUR")),
                ("alpha", Money(2, "USD")),
                ("zeta", Money(1, "USD")),
            ],
        )

    def test_entries_preserve_order_and_are_copied(self) -> None:
        ledger = Ledger()
        ledger.post("b", Money(1, "USD"))
        ledger.post("a", Money(2, "USD"))
        entries = ledger.entries()
        self.assertEqual(entries, [("b", Money(1, "USD")), ("a", Money(2, "USD"))])
        entries.clear()
        self.assertEqual(len(ledger.entries()), 2)

    def test_post_rejects_invalid_input(self) -> None:
        ledger = Ledger()
        with self.assertRaises(TypeError):
            ledger.post(1, Money(1, "USD"))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ledger.post("  ", Money(1, "USD"))
        with self.assertRaises(TypeError):
            ledger.post("cash", 100)  # type: ignore[arg-type]
        self.assertEqual(ledger.entries(), [])

    def test_transfer(self) -> None:
        ledger = Ledger()
        ledger.post("a", Money(500, "EUR"))
        ledger.transfer("a", "b", Money(200, "EUR"))
        self.assertEqual(ledger.balance("a", "EUR"), Money(300, "EUR"))
        self.assertEqual(ledger.balance("b", "EUR"), Money(200, "EUR"))
        self.assertEqual(sum_money([m for _, m in ledger.balances()], "EUR"), Money(500, "EUR"))

    def test_transfer_rejections_leave_ledger_unchanged(self) -> None:
        ledger = Ledger()
        cases = [
            (ValueError, ("a", "a", Money(1, "EUR"))),
            (ValueError, ("a", "", Money(1, "EUR"))),
            (TypeError, ("a", None, Money(1, "EUR"))),
            (ValueError, ("a", "b", Money(0, "EUR"))),
            (ValueError, ("a", "b", Money(-1, "EUR"))),
            (TypeError, ("a", "b", 1)),
        ]
        for error, args in cases:
            with self.subTest(args=args), self.assertRaises(error):
                ledger.transfer(*args)  # type: ignore[arg-type]
        self.assertEqual(ledger.entries(), [])
        self.assertEqual(ledger.balances(), [])


if __name__ == "__main__":
    unittest.main()
