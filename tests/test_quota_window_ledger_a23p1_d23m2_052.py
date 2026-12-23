import dataclasses
import unittest

from repo_ready.quota_window_ledger_a23p1_d23m2_052 import (
    QuotaStatus,
    QuotaWindowLedger,
)


class TestConsume(unittest.TestCase):
    def test_reports_full_status(self) -> None:
        ledger = QuotaWindowLedger(limit=3, window_size=60)
        self.assertEqual(
            ledger.consume("acme", now=75),
            QuotaStatus(
                tenant="acme",
                allowed=True,
                limit=3,
                used=1,
                remaining=2,
                window_start=60,
                reset_at=120,
            ),
        )

    def test_exhausts_quota_then_rejects(self) -> None:
        ledger = QuotaWindowLedger(limit=2, window_size=10)
        results = [ledger.consume("acme", now=t) for t in (0, 1, 2, 3)]
        self.assertEqual([r.allowed for r in results], [True, True, False, False])
        self.assertEqual([r.used for r in results], [1, 2, 2, 2])
        self.assertEqual([r.remaining for r in results], [1, 0, 0, 0])

    def test_rejected_cost_consumes_nothing(self) -> None:
        ledger = QuotaWindowLedger(limit=5, window_size=10)
        ledger.consume("acme", now=0, cost=3)
        rejected = ledger.consume("acme", now=1, cost=3)
        self.assertFalse(rejected.allowed)
        self.assertEqual(rejected.remaining, 2)
        accepted = ledger.consume("acme", now=2, cost=2)
        self.assertTrue(accepted.allowed)
        self.assertEqual(accepted.remaining, 0)

    def test_zero_limit_rejects_everything(self) -> None:
        status = QuotaWindowLedger(limit=0, window_size=10).consume("acme", now=0)
        self.assertFalse(status.allowed)
        self.assertEqual((status.used, status.remaining), (0, 0))

    def test_tenants_are_independent(self) -> None:
        ledger = QuotaWindowLedger(limit=1, window_size=10)
        self.assertTrue(ledger.consume("a", now=25).allowed)
        self.assertFalse(ledger.consume("a", now=25).allowed)
        self.assertTrue(ledger.consume("b", now=5).allowed)


class TestRollover(unittest.TestCase):
    def test_boundary_tick_starts_new_window(self) -> None:
        ledger = QuotaWindowLedger(limit=1, window_size=10)
        ledger.consume("acme", now=0)
        self.assertFalse(ledger.consume("acme", now=9).allowed)
        status = ledger.consume("acme", now=10)
        self.assertTrue(status.allowed)
        self.assertEqual((status.window_start, status.reset_at), (10, 20))

    def test_skipped_windows_do_not_accumulate_quota(self) -> None:
        ledger = QuotaWindowLedger(limit=2, window_size=10)
        ledger.consume("acme", now=0)
        status = ledger.consume("acme", now=1005)
        self.assertEqual((status.used, status.remaining), (1, 1))
        self.assertEqual(status.window_start, 1000)

    def test_windows_align_to_origin(self) -> None:
        ledger = QuotaWindowLedger(limit=1, window_size=10, origin=3)
        cases = {-8: -17, 2: -7, 3: 3, 12: 3, 13: 13}
        for now, start in cases.items():
            with self.subTest(now=now):
                self.assertEqual(ledger.peek("acme", now=now).window_start, start)

    def test_earlier_window_is_refused_without_changing_state(self) -> None:
        ledger = QuotaWindowLedger(limit=2, window_size=10)
        ledger.consume("acme", now=15)
        for method in (ledger.consume, ledger.peek):
            with self.subTest(method=method.__name__):
                with self.assertRaises(ValueError):
                    method("acme", now=9)
        self.assertEqual(ledger.peek("acme", now=15).used, 1)

    def test_out_of_order_within_window_is_counted(self) -> None:
        ledger = QuotaWindowLedger(limit=2, window_size=10)
        ledger.consume("acme", now=18)
        self.assertEqual(ledger.consume("acme", now=11).used, 2)

    def test_rejected_consume_still_advances_window(self) -> None:
        ledger = QuotaWindowLedger(limit=1, window_size=10)
        ledger.consume("acme", now=0)
        self.assertFalse(ledger.consume("acme", now=10, cost=2).allowed)
        with self.assertRaises(ValueError):
            ledger.consume("acme", now=9)


class TestPeek(unittest.TestCase):
    def test_does_not_consume(self) -> None:
        ledger = QuotaWindowLedger(limit=2, window_size=10)
        first = ledger.peek("acme", now=0)
        self.assertEqual(ledger.peek("acme", now=0), first)
        self.assertEqual((first.allowed, first.used, first.remaining), (True, 0, 2))

    def test_reports_whether_cost_would_fit(self) -> None:
        ledger = QuotaWindowLedger(limit=3, window_size=10)
        ledger.consume("acme", now=0)
        self.assertTrue(ledger.peek("acme", now=0, cost=2).allowed)
        self.assertFalse(ledger.peek("acme", now=0, cost=3).allowed)

    def test_future_peek_does_not_roll_state_over(self) -> None:
        ledger = QuotaWindowLedger(limit=2, window_size=10)
        ledger.consume("acme", now=0)
        self.assertEqual(ledger.peek("acme", now=50).used, 0)
        self.assertEqual(ledger.peek("acme", now=1).used, 1)


class TestValidation(unittest.TestCase):
    def test_constructor_rejects_bad_values(self) -> None:
        for kwargs, error in (
            ({"limit": -1, "window_size": 10}, ValueError),
            ({"limit": 1, "window_size": 0}, ValueError),
            ({"limit": 1.5, "window_size": 10}, TypeError),
            ({"limit": True, "window_size": 10}, TypeError),
            ({"limit": 1, "window_size": 10, "origin": 0.5}, TypeError),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(error):
                    QuotaWindowLedger(**kwargs)

    def test_requests_reject_bad_values(self) -> None:
        ledger = QuotaWindowLedger(limit=1, window_size=10)
        for args, error in (
            (("", 0), ValueError),
            ((None, 0), TypeError),
            (("acme", 1.0), TypeError),
            (("acme", 0, 0), ValueError),
            (("acme", 0, -1), ValueError),
            (("acme", 0, True), TypeError),
        ):
            with self.subTest(args=args):
                with self.assertRaises(error):
                    ledger.consume(*args)
        self.assertEqual(ledger.peek("acme", now=0).used, 0)

    def test_status_is_immutable(self) -> None:
        status = QuotaWindowLedger(limit=1, window_size=10).peek("acme", now=0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            status.used = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
