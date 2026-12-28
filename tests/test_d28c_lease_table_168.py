import dataclasses
import unittest

from repo_ready.d28c_lease_table_168 import (
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
)


class TestLease(unittest.TestCase):
    def test_is_active_boundary(self) -> None:
        lease = Lease("db", "w1", 1, 10, 15)
        self.assertTrue(lease.is_active(10))
        self.assertTrue(lease.is_active(14))
        self.assertFalse(lease.is_active(15))

    def test_is_frozen_and_round_trips(self) -> None:
        lease = Lease("db", "w1", 1, 0, 5)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.token = 2  # type: ignore[misc]
        self.assertEqual(
            lease.to_record(),
            {"resource": "db", "holder": "w1", "token": 1, "granted_at": 0, "expires_at": 5},
        )

    def test_rejects_invalid_fields(self) -> None:
        bad = [
            ("", "w1", 1, 0, 5),
            (" db", "w1", 1, 0, 5),
            ("db", "w\n1", 1, 0, 5),
            ("db", 7, 1, 0, 5),
            ("db", "w1", 0, 0, 5),
            ("db", "w1", True, 0, 5),
            ("db", "w1", 1, -1, 5),
            ("db", "w1", 1, 5, 5),
            ("db", "w1", 1, 0, 2.5),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(LeaseError):
                Lease(*args)

    def test_is_active_rejects_bad_now(self) -> None:
        for now in (-1, "3", None, False):
            with self.subTest(now=now), self.assertRaises(LeaseError):
                Lease("db", "w1", 1, 0, 5).is_active(now)


class TestGrant(unittest.TestCase):
    def test_grants_with_increasing_tokens(self) -> None:
        table = LeaseTable()
        first = table.grant("db", "w1", now=0, ttl=10)
        second = table.grant("cache", "w2", now=1, ttl=5)
        self.assertEqual(first, Lease("db", "w1", 1, 0, 10))
        self.assertEqual(second, Lease("cache", "w2", 2, 1, 6))

    def test_active_lease_conflicts_even_for_same_holder(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=0, ttl=10)
        for holder in ("w1", "w2"):
            with self.subTest(holder=holder), self.assertRaises(LeaseConflictError):
                table.grant("db", holder, now=9, ttl=1)

    def test_expired_lease_is_replaced_with_new_token(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=0, ttl=10)
        lease = table.grant("db", "w2", now=10, ttl=3)
        self.assertEqual(lease, Lease("db", "w2", 2, 10, 13))

    def test_rejects_invalid_arguments(self) -> None:
        bad = [
            {"resource": "", "holder": "w1", "now": 0, "ttl": 1},
            {"resource": "db", "holder": None, "now": 0, "ttl": 1},
            {"resource": "db", "holder": "w1", "now": -1, "ttl": 1},
            {"resource": "db", "holder": "w1", "now": 0, "ttl": 0},
            {"resource": "db", "holder": "w1", "now": 0, "ttl": True},
            {"resource": "db", "holder": "w1", "now": 1.0, "ttl": 1},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LeaseError):
                LeaseTable().grant(**kwargs)

    def test_rejects_clock_moving_backwards(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=5, ttl=1)
        with self.assertRaises(LeaseError):
            table.grant("cache", "w1", now=4, ttl=1)
        self.assertEqual(table.grant("cache", "w1", now=5, ttl=1).token, 2)

    def test_rejected_call_does_not_advance_clock(self) -> None:
        table = LeaseTable()
        with self.assertRaises(LeaseError):
            table.grant("db", "w1", now=9, ttl=0)
        with self.assertRaises(LeaseError):
            table.check_token("db", 0, now=9)
        self.assertEqual(table.grant("db", "w1", now=0, ttl=1).token, 1)


class TestRenewAndRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("db", "w1", now=0, ttl=10)

    def test_renew_keeps_token_and_extends(self) -> None:
        renewed = self.table.renew("db", "w1", 1, now=8, ttl=10)
        self.assertEqual(renewed, Lease("db", "w1", 1, 0, 18))
        self.assertEqual(self.table.get("db", now=17), renewed)

    def test_renew_never_shortens(self) -> None:
        self.assertEqual(self.table.renew("db", "w1", 1, now=1, ttl=2).expires_at, 10)

    def test_renew_rejects_wrong_holder_token_or_expiry(self) -> None:
        cases = [
            ("db", "w2", 1, 5),
            ("db", "w1", 2, 5),
            ("db", "w1", 1, 10),
            ("cache", "w1", 1, 10),
        ]
        for resource, holder, token, now in cases:
            with self.subTest(resource=resource, holder=holder, token=token, now=now):
                with self.assertRaises(StaleTokenError):
                    self.table.renew(resource, holder, token, now=now, ttl=5)

    def test_renew_rejects_invalid_arguments(self) -> None:
        for kwargs in ({"token": 0, "ttl": 1}, {"token": "1", "ttl": 1}, {"token": 1, "ttl": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(LeaseError):
                self.table.renew("db", "w1", now=1, **kwargs)

    def test_release_removes_lease(self) -> None:
        self.assertEqual(self.table.release("db", "w1", 1, now=3), self.lease)
        self.assertIsNone(self.table.get("db", now=3))
        self.assertEqual(self.table.snapshot(), [])
        with self.assertRaises(StaleTokenError):
            self.table.release("db", "w1", 1, now=3)

    def test_release_rejects_stale_holder(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.release("db", "w2", 1, now=3)
        self.assertEqual(self.table.get("db", now=3), self.lease)


class TestFencing(unittest.TestCase):
    def test_old_token_is_fenced_after_regrant(self) -> None:
        table = LeaseTable()
        old = table.grant("db", "w1", now=0, ttl=5)
        self.assertEqual(table.check_token("db", old.token, now=4), old)
        new = table.grant("db", "w2", now=5, ttl=5)
        with self.assertRaises(StaleTokenError):
            table.check_token("db", old.token, now=5)
        self.assertEqual(table.check_token("db", new.token, now=5), new)
        with self.assertRaises(StaleTokenError):
            table.renew("db", "w1", old.token, now=6, ttl=5)

    def test_token_is_stale_once_expired_or_unknown(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", now=0, ttl=5)
        with self.assertRaises(StaleTokenError):
            table.check_token("cache", lease.token, now=1)
        with self.assertRaises(StaleTokenError):
            table.check_token("db", lease.token, now=5)

    def test_check_token_rejects_invalid_token(self) -> None:
        for token in (0, -3, True, "1"):
            with self.subTest(token=token), self.assertRaises(LeaseError):
                LeaseTable().check_token("db", token, now=0)


class TestSweepAndQueries(unittest.TestCase):
    def test_empty_table(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.sweep(now=0), ())
        self.assertEqual(table.active(now=0), ())
        self.assertIsNone(table.get("db", now=0))
        self.assertEqual(table.snapshot(), [])

    def test_sweep_orders_by_expiry_then_resource(self) -> None:
        table = LeaseTable()
        table.grant("zeta", "w1", now=0, ttl=3)
        table.grant("alpha", "w2", now=0, ttl=3)
        table.grant("beta", "w3", now=0, ttl=2)
        table.grant("gamma", "w4", now=0, ttl=9)
        swept = table.sweep(now=3)
        self.assertEqual([lease.resource for lease in swept], ["beta", "alpha", "zeta"])
        self.assertEqual([lease.resource for lease in table.active(now=3)], ["gamma"])
        self.assertEqual(table.sweep(now=3), ())

    def test_active_and_snapshot_order_by_resource(self) -> None:
        table = LeaseTable()
        table.grant("b", "w1", now=0, ttl=1)
        table.grant("a", "w1", now=0, ttl=5)
        table.grant("c", "w1", now=0, ttl=5)
        self.assertEqual([lease.resource for lease in table.active(now=1)], ["a", "c"])
        self.assertEqual([record["resource"] for record in table.snapshot()], ["a", "b", "c"])

    def test_queries_reject_invalid_now(self) -> None:
        table = LeaseTable()
        for call in (table.sweep, table.active):
            with self.subTest(call=call.__name__), self.assertRaises(LeaseError):
                call(now=-1)
        with self.assertRaises(LeaseError):
            table.get("", now=0)


class TestFromRecords(unittest.TestCase):
    def test_round_trip_continues_tokens_and_clock(self) -> None:
        source = LeaseTable()
        source.grant("db", "w1", now=0, ttl=10)
        source.grant("cache", "w2", now=4, ttl=10)
        table = LeaseTable.from_records(source.snapshot())
        self.assertEqual(table.snapshot(), source.snapshot())
        self.assertEqual(table.grant("queue", "w3", now=4, ttl=1).token, 3)
        with self.assertRaises(LeaseError):
            table.grant("other", "w3", now=3, ttl=1)

    def test_empty_records(self) -> None:
        table = LeaseTable.from_records([])
        self.assertEqual(table.snapshot(), [])
        self.assertEqual(table.grant("db", "w1", now=0, ttl=1).token, 1)

    def test_rejects_malformed_records(self) -> None:
        good = {"resource": "db", "holder": "w1", "token": 1, "granted_at": 0, "expires_at": 5}
        cases = [
            "db",
            {"db": good},
            None,
            [["db"]],
            [{k: v for k, v in good.items() if k != "token"}],
            [{**good, "extra": 1}],
            [{**good, "token": "1"}],
            [{**good, "expires_at": 0}],
            [good, {**good, "token": 2}],
            [good, {**good, "resource": "cache"}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(LeaseError):
                LeaseTable.from_records(records)


if __name__ == "__main__":
    unittest.main()
