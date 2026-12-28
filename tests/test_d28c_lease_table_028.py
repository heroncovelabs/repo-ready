import json
import unittest

from repo_ready.d28c_lease_table_028 import (
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseNotFoundError,
    LeaseTable,
    StaleTokenError,
)


def record(**overrides):
    base = {"resource": "db", "holder": "w1", "token": 1, "granted_at": 0, "expires_at": 10}
    base.update(overrides)
    return base


class TestLease(unittest.TestCase):
    def test_active_until_expiry_boundary(self) -> None:
        lease = Lease("db", "w1", 1, 5, 10)
        self.assertTrue(lease.is_active(5))
        self.assertTrue(lease.is_active(9))
        self.assertFalse(lease.is_active(10))
        self.assertFalse(lease.is_active(11))

    def test_record_round_trip(self) -> None:
        lease = Lease("db", "w1", 3, 0, 1)
        self.assertEqual(Lease.from_record(lease.to_record()), lease)
        json.dumps(lease.to_record())

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            ("", "w1", 1, 0, 1),
            ("  ", "w1", 1, 0, 1),
            (" db", "w1", 1, 0, 1),
            ("db", None, 1, 0, 1),
            ("db", "w1", 0, 0, 1),
            ("db", "w1", True, 0, 1),
            ("db", "w1", 1.0, 0, 1),
            ("db", "w1", 1, -1, 1),
            ("db", "w1", 1, 5, 5),
            ("db", "w1", 1, 5, 4),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(LeaseError):
                Lease(*args)

    def test_is_active_rejects_bad_now(self) -> None:
        lease = Lease("db", "w1", 1, 0, 1)
        for now in (-1, "3", None, False):
            with self.subTest(now=now), self.assertRaises(LeaseError):
                lease.is_active(now)

    def test_from_record_rejects_malformed(self) -> None:
        missing = record()
        del missing["token"]
        cases = [
            missing,
            record(extra=1),
            {**record(), 7: "x"},
            ["db", "w1", 1, 0, 10],
            None,
            record(token="1"),
        ]
        for bad in cases:
            with self.subTest(record=bad), self.assertRaises(LeaseError):
                Lease.from_record(bad)


class TestGrant(unittest.TestCase):
    def test_grant_issues_increasing_tokens(self) -> None:
        table = LeaseTable()
        first = table.grant("db", "w1", now=0, ttl=10)
        second = table.grant("cache", "w2", now=1, ttl=1)
        self.assertEqual(first, Lease("db", "w1", 1, 0, 10))
        self.assertEqual(second, Lease("cache", "w2", 2, 1, 2))
        self.assertEqual(len(table), 2)

    def test_conflict_while_active(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=0, ttl=10)
        for holder in ("w1", "w2"):
            with self.subTest(holder=holder), self.assertRaises(LeaseConflictError):
                table.grant("db", holder, now=9, ttl=5)

    def test_regrant_after_expiry_boundary_gets_new_token(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=0, ttl=10)
        lease = table.grant("db", "w2", now=10, ttl=3)
        self.assertEqual(lease, Lease("db", "w2", 2, 10, 13))

    def test_tokens_never_reused_after_release(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", now=0, ttl=5)
        table.release("db", "w1", lease.token, now=1)
        self.assertEqual(table.grant("db", "w1", now=1, ttl=5).token, 2)

    def test_rejects_invalid_arguments(self) -> None:
        cases = [
            {"resource": "", "holder": "w1", "now": 0, "ttl": 1},
            {"resource": "db", "holder": "w1 ", "now": 0, "ttl": 1},
            {"resource": 3, "holder": "w1", "now": 0, "ttl": 1},
            {"resource": "db", "holder": "w1", "now": -1, "ttl": 1},
            {"resource": "db", "holder": "w1", "now": 0, "ttl": 0},
            {"resource": "db", "holder": "w1", "now": 0, "ttl": True},
            {"resource": "db", "holder": "w1", "now": 0, "ttl": 1.5},
        ]
        for kwargs in cases:
            table = LeaseTable()
            with self.subTest(kwargs=kwargs), self.assertRaises(LeaseError):
                table.grant(**kwargs)
            self.assertEqual(len(table), 0)

    def test_clock_must_not_move_backwards(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=5, ttl=1)
        with self.assertRaises(LeaseError):
            table.grant("cache", "w1", now=4, ttl=1)
        with self.assertRaises(LeaseError):
            table.sweep(4)
        self.assertEqual(table.sweep(5), ())


class TestRenewAndRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("db", "w1", now=0, ttl=10)

    def test_renew_extends_and_keeps_token(self) -> None:
        renewed = self.table.renew("db", "w1", self.lease.token, now=9, ttl=10)
        self.assertEqual(renewed, Lease("db", "w1", 1, 0, 19))
        self.assertEqual(self.table.get("db", now=18), renewed)
        self.assertIsNone(self.table.get("db", now=19))

    def test_renew_can_shorten(self) -> None:
        renewed = self.table.renew("db", "w1", 1, now=2, ttl=1)
        self.assertEqual(renewed.expires_at, 3)

    def test_renew_rejects_expired_lease(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("db", "w1", 1, now=10, ttl=5)

    def test_renew_rejects_wrong_holder_or_token(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("db", "w2", 1, now=1, ttl=5)
        with self.assertRaises(StaleTokenError):
            self.table.renew("db", "w1", 2, now=1, ttl=5)
        self.assertEqual(self.table.get("db", now=1), self.lease)

    def test_renew_unknown_resource(self) -> None:
        with self.assertRaises(LeaseNotFoundError):
            self.table.renew("cache", "w1", 1, now=1, ttl=5)

    def test_renew_rejects_invalid_arguments(self) -> None:
        for token, ttl in ((0, 5), ("1", 5), (1, 0), (1, -3)):
            with self.subTest(token=token, ttl=ttl), self.assertRaises(LeaseError):
                self.table.renew("db", "w1", token, now=1, ttl=ttl)

    def test_release_removes_lease(self) -> None:
        self.assertEqual(self.table.release("db", "w1", 1, now=3), self.lease)
        self.assertEqual(len(self.table), 0)
        with self.assertRaises(LeaseNotFoundError):
            self.table.release("db", "w1", 1, now=3)

    def test_release_is_fenced(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.release("db", "w2", 1, now=1)
        with self.assertRaises(StaleTokenError):
            self.table.release("db", "w1", 1, now=10)
        self.assertEqual(len(self.table), 1)


class TestFencing(unittest.TestCase):
    def test_stale_token_after_takeover(self) -> None:
        table = LeaseTable()
        old = table.grant("db", "w1", now=0, ttl=5)
        new = table.grant("db", "w2", now=5, ttl=5)
        self.assertEqual(table.check_token("db", new.token, now=6), new)
        with self.assertRaises(StaleTokenError):
            table.check_token("db", old.token, now=6)
        with self.assertRaises(StaleTokenError):
            table.renew("db", "w1", old.token, now=6, ttl=5)

    def test_check_token_boundaries(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", now=0, ttl=1)
        self.assertEqual(table.check_token("db", lease.token, now=0), lease)
        with self.assertRaises(StaleTokenError):
            table.check_token("db", lease.token, now=1)

    def test_check_token_errors(self) -> None:
        table = LeaseTable()
        with self.assertRaises(LeaseNotFoundError):
            table.check_token("db", 1, now=0)
        for token in (0, -1, None, True):
            with self.subTest(token=token), self.assertRaises(LeaseError):
                table.check_token("db", token, now=0)


class TestSweepAndQueries(unittest.TestCase):
    def test_empty_table(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.sweep(0), ())
        self.assertEqual(table.active(0), ())
        self.assertIsNone(table.get("db", 0))
        self.assertEqual(table.to_records(), [])

    def test_sweep_returns_expired_in_deterministic_order(self) -> None:
        table = LeaseTable()
        table.grant("zeta", "w1", now=0, ttl=3)
        table.grant("alpha", "w2", now=0, ttl=3)
        table.grant("mid", "w3", now=0, ttl=2)
        table.grant("keep", "w4", now=0, ttl=4)
        swept = table.sweep(3)
        self.assertEqual([lease.resource for lease in swept], ["mid", "alpha", "zeta"])
        self.assertEqual([lease.resource for lease in table.active(3)], ["keep"])
        self.assertEqual(table.sweep(3), ())

    def test_active_and_records_sorted_by_resource(self) -> None:
        table = LeaseTable()
        for name in ("c", "a", "b"):
            table.grant(name, "w", now=0, ttl=5 if name != "b" else 1)
        self.assertEqual([lease.resource for lease in table.active(1)], ["a", "c"])
        self.assertEqual([row["resource"] for row in table.to_records()], ["a", "b", "c"])

    def test_query_rejects_bad_now(self) -> None:
        table = LeaseTable()
        for method in (table.sweep, table.active):
            with self.subTest(method=method.__name__), self.assertRaises(LeaseError):
                method("1")
        with self.assertRaises(LeaseError):
            table.get("", 0)


class TestRecords(unittest.TestCase):
    def test_round_trip_continues_tokens_and_clock(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=0, ttl=10)
        table.grant("cache", "w2", now=4, ttl=10)
        restored = LeaseTable.from_records(table.to_records())
        self.assertEqual(restored.to_records(), table.to_records())
        self.assertEqual(restored.grant("queue", "w3", now=4, ttl=1).token, 3)
        with self.assertRaises(LeaseError):
            restored.sweep(3)

    def test_empty_records(self) -> None:
        table = LeaseTable.from_records([])
        self.assertEqual(len(table), 0)
        self.assertEqual(table.grant("db", "w1", now=0, ttl=1).token, 1)

    def test_rejects_malformed_records(self) -> None:
        cases = [
            "db",
            record(),
            5,
            [record(), record(token=2)],
            [record(), record(resource="cache")],
            [record(holder="")],
            [record(expires_at=0)],
            [record(), None],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(LeaseError):
                LeaseTable.from_records(records)


if __name__ == "__main__":
    unittest.main()
