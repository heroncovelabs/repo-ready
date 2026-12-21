import unittest
from decimal import Decimal

from repo_ready.bt_subnet_payout_catchup_monitor import (
    EVENT_CROSSED_ABOVE,
    EVENT_CROSSED_BELOW,
    EVENT_NONE,
    STATE_CAUGHT_UP,
    STATE_NO_MINERS,
    STATE_OWED,
    PayoutCatchupMonitor,
    evaluate,
    first_catchup_index,
)


class TestEvaluate(unittest.TestCase):
    def test_all_below(self) -> None:
        state, over, total = evaluate({"a": 1, "b": "2.5"}, 3)
        self.assertEqual(state, STATE_CAUGHT_UP)
        self.assertEqual(over, ())
        self.assertEqual(total, Decimal("3.5"))

    def test_equal_to_threshold_is_not_below(self) -> None:
        state, over, _ = evaluate({"a": 3, "b": 1}, 3)
        self.assertEqual(state, STATE_OWED)
        self.assertEqual(over, ("a",))

    def test_over_sorted(self) -> None:
        _, over, _ = evaluate({"z": 10, "a": 10, "m": 0}, 5)
        self.assertEqual(over, ("a", "z"))

    def test_empty(self) -> None:
        self.assertEqual(evaluate({}, 1)[0], STATE_NO_MINERS)

    def test_invalid(self) -> None:
        for bad in (0, -1, "x", True, float("nan")):
            with self.subTest(threshold=bad):
                with self.assertRaises(ValueError):
                    evaluate({"a": 1}, bad)
        for bad in (-1, "x", None, float("inf")):
            with self.subTest(balance=bad):
                with self.assertRaises(ValueError):
                    evaluate({"a": bad}, 1)


class TestMonitor(unittest.TestCase):
    def test_crossing_sequence(self) -> None:
        m = PayoutCatchupMonitor("0.5")
        snaps = (
            {"a": 5, "b": 1},
            {"a": 1, "b": 1},
            {"a": "0.1", "b": 0},
            {"a": "0.2", "b": 0},
            {"a": 2, "b": 0},
            {"a": 0, "b": 0},
        )
        events = [m.observe(s).event for s in snaps]
        self.assertEqual(
            events,
            [
                EVENT_NONE,
                EVENT_NONE,
                EVENT_CROSSED_BELOW,
                EVENT_NONE,
                EVENT_CROSSED_ABOVE,
                EVENT_CROSSED_BELOW,
            ],
        )

    def test_first_observation_caught_up_is_crossing(self) -> None:
        r = PayoutCatchupMonitor(1).observe({"a": 0})
        self.assertTrue(r.caught_up)
        self.assertTrue(r.crossed_below)

    def test_empty_not_crossing(self) -> None:
        m = PayoutCatchupMonitor(1)
        self.assertEqual(m.observe({}).event, EVENT_NONE)
        self.assertTrue(m.observe({"a": 0}).crossed_below)

    def test_report_fields(self) -> None:
        r = PayoutCatchupMonitor(2).observe({"a": 3, "b": 1})
        self.assertEqual(r.miner_count, 2)
        self.assertEqual(r.above_threshold, ("a",))
        self.assertEqual(r.total_owed, Decimal(4))
        self.assertFalse(r.caught_up)

    def test_bad_threshold(self) -> None:
        with self.assertRaises(ValueError):
            PayoutCatchupMonitor(0)


class TestFirstIndex(unittest.TestCase):
    def test_found(self) -> None:
        snaps = [{"a": 9}, {"a": 4}, {"a": 1}]
        self.assertEqual(first_catchup_index(snaps, 2), 2)

    def test_not_found(self) -> None:
        self.assertIsNone(first_catchup_index([{"a": 9}, {}], 2))


if __name__ == "__main__":
    unittest.main()
