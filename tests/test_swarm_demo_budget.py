import unittest

from repo_ready.swarm_demo_budget import summarize_budget


class TestSummarizeBudget(unittest.TestCase):
    def test_exact_cents(self) -> None:
        r = summarize_budget("1.00", ["0.10", "0.20", "0.30"])
        self.assertEqual(r["spent_usd"], "0.60")
        self.assertEqual(r["remaining_usd"], "0.40")
        self.assertEqual(r["cap_usd"], "1.00")
        self.assertEqual(r["item_count"], 3)
        self.assertIs(r["over_budget"], False)

    def test_empty_items(self) -> None:
        r = summarize_budget("5", [])
        self.assertEqual(r["spent_usd"], "0")
        self.assertEqual(r["remaining_usd"], "5")
        self.assertEqual(r["item_count"], 0)
        self.assertFalse(r["over_budget"])

    def test_exactly_at_cap(self) -> None:
        r = summarize_budget("0.30", ["0.10", "0.20"])
        self.assertFalse(r["over_budget"])
        self.assertEqual(r["remaining_usd"], "0.00")

    def test_over_budget(self) -> None:
        r = summarize_budget("1.00", ["0.60", "0.41"])
        self.assertTrue(r["over_budget"])
        self.assertEqual(r["remaining_usd"], "-0.01")

    def test_large_precision(self) -> None:
        big = "1" + "0" * 40 + ".01"
        r = summarize_budget(big, [big])
        self.assertEqual(r["remaining_usd"], "0.00")

    def test_invalid_cap(self) -> None:
        for bad in ["-1", "abc", "", "1e3", "NaN", "Infinity", " 1", "1.", ".5", "1,0"]:
            with self.assertRaises(ValueError, msg=bad):
                summarize_budget(bad, [])

    def test_invalid_items(self) -> None:
        for bad in ["-0.01", "x", "", "nan", "1e2"]:
            with self.assertRaises(ValueError, msg=bad):
                summarize_budget("1", ["0.10", bad])

    def test_non_string_inputs(self) -> None:
        with self.assertRaises(ValueError):
            summarize_budget(1, [])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            summarize_budget("1", [0.1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            summarize_budget("1", "0.1")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
