import unittest
from decimal import Decimal

from repo_ready.currency_minor_unit_ledger_a23p2_d23m2_093 import (
    CurrencyMismatchError,
    Money,
    MoneyError,
    currency_exponent,
    total,
)


class TestMoney(unittest.TestCase):
    def test_exponents(self) -> None:
        self.assertEqual(currency_exponent("USD"), 2)
        self.assertEqual(currency_exponent("JPY"), 0)
        self.assertEqual(currency_exponent("KWD"), 3)
        for bad in ("usd", "XXX", "", None):
            with self.assertRaises(MoneyError):
                currency_exponent(bad)  # type: ignore[arg-type]

    def test_from_major(self) -> None:
        self.assertEqual(Money.from_major("USD", "12.34").minor, 1234)
        self.assertEqual(Money.from_major("JPY", 500).minor, 500)
        self.assertEqual(Money.from_major("KWD", Decimal("1.5")).minor, 1500)
        self.assertEqual(Money.from_major("USD", "-0.05").minor, -5)
        self.assertEqual(Money.from_major("USD", "1.100").minor, 110)

    def test_from_major_errors(self) -> None:
        for bad in ("1.005", "abc", "NaN", "Infinity", 1.5, True, None):
            with self.assertRaises(MoneyError):
                Money.from_major("USD", bad)  # type: ignore[arg-type]
        with self.assertRaises(MoneyError):
            Money.from_major("JPY", "1.5")

    def test_construction_errors(self) -> None:
        with self.assertRaises(MoneyError):
            Money("USD", 1.0)  # type: ignore[arg-type]
        with self.assertRaises(MoneyError):
            Money("USD", True)
        with self.assertRaises(MoneyError):
            Money("ZZZ", 1)

    def test_to_major_and_format(self) -> None:
        self.assertEqual(Money("USD", 1234).to_major(), Decimal("12.34"))
        self.assertEqual(Money("USD", 1234).format(), "USD 12.34")
        self.assertEqual(Money("USD", -5).format(), "USD -0.05")
        self.assertEqual(Money("JPY", -7).format(), "JPY -7")
        self.assertEqual(Money("KWD", 1).format(), "KWD 0.001")

    def test_arithmetic(self) -> None:
        a, b = Money("USD", 100), Money("USD", 250)
        self.assertEqual(a + b, Money("USD", 350))
        self.assertEqual(a - b, Money("USD", -150))
        self.assertEqual(-a, Money("USD", -100))
        self.assertEqual(a * 3, Money("USD", 300))
        self.assertEqual(3 * a, Money("USD", 300))
        self.assertTrue(a < b and b > a and a <= a and b >= b)
        with self.assertRaises(MoneyError):
            a * 1.5  # type: ignore[operator]

    def test_cross_currency_rejected(self) -> None:
        usd, eur = Money("USD", 1), Money("EUR", 1)
        for op in (lambda: usd + eur, lambda: usd - eur, lambda: usd < eur, lambda: usd >= eur):
            with self.assertRaises(CurrencyMismatchError):
                op()
        self.assertNotEqual(usd, eur)
        with self.assertRaises(MoneyError):
            usd + 1  # type: ignore[operator]

    def test_allocate(self) -> None:
        parts = Money("USD", 100).allocate([1, 1, 1])
        self.assertEqual([p.minor for p in parts], [34, 33, 33])
        self.assertEqual([p.minor for p in Money("USD", -100).allocate([1, 1, 1])], [-34, -33, -33])
        self.assertEqual([p.minor for p in Money("USD", 5).allocate([0, 1])], [0, 5])
        self.assertEqual([p.minor for p in Money("USD", 2).allocate([0, 1, 1, 1])], [0, 1, 1, 0])

    def test_allocate_errors(self) -> None:
        for bad in ([], [0, 0], [-1, 2], [1.5]):
            with self.assertRaises(MoneyError):
                Money("USD", 10).allocate(bad)  # type: ignore[arg-type]

    def test_total(self) -> None:
        self.assertEqual(total("USD", []), Money("USD", 0))
        self.assertEqual(total("USD", [Money("USD", 1), Money("USD", 2)]), Money("USD", 3))
        with self.assertRaises(CurrencyMismatchError):
            total("USD", [Money("EUR", 1)])


if __name__ == "__main__":
    unittest.main()
