import unittest

from repo_ready.cockpit_spend import compute_burn_rate


class TestBurnRate(unittest.TestCase):
    def test_normal_burn(self) -> None:
        r = compute_burn_rate("100.00", "25.00", 30)
        self.assertEqual(r["cap_usd"], "100.00")
        self.assertEqual(r["spent_usd"], "25.00")
        self.assertEqual(r["remaining_usd"], "75.00")
        self.assertEqual(r["utilization_pct"], "25.00")
        self.assertEqual(r["usd_per_hour"], "50.00")
        self.assertFalse(r["over_cap"])

    def test_exact_decimal(self) -> None:
        r = compute_burn_rate("0.30", "0.10", 60)
        self.assertEqual(r["remaining_usd"], "0.20")
        self.assertEqual(r["utilization_pct"], "33.33")

    def test_zero_elapsed(self) -> None:
        r = compute_burn_rate("10", "5", 0)
        self.assertEqual(r["usd_per_hour"], "0.00")

    def test_over_cap(self) -> None:
        r = compute_burn_rate("10.00", "12.50", 60)
        self.assertTrue(r["over_cap"])
        self.assertEqual(r["remaining_usd"], "-2.50")
        self.assertEqual(r["utilization_pct"], "125.00")

    def test_invalid_inputs(self) -> None:
        bad = [
            ("abc", "1", 1),
            ("1", "x", 1),
            ("", "1", 1),
            ("NaN", "1", 1),
            ("Infinity", "1", 1),
            ("-1", "1", 1),
            ("1", "-1", 1),
            ("1", "1", -1),
            ("1", "1", float("nan")),
            ("1", "1", float("inf")),
            ("0", "0", 1),
            (10, "1", 1),
            ("1", "1", "5"),
            ("1", "1", True),
        ]
        for args in bad:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    compute_burn_rate(*args)


if __name__ == "__main__":
    unittest.main()
