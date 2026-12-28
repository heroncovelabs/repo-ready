import dataclasses
import unittest

from repo_ready.d28c_lease_table_118 import (
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
)


class TestLease(unittest.TestCase):
    def test_expiry_boundary(self) -> None:
        lease = Lease("db", "w1", 1, 10, 15)
        self.assertFalse(lease.is_expired(14))
        self.assertTrue(lease.is_expired(15))

    def test_frozen(self) -> None:
        lease = Lease("db", "w1", 1, 0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.token = 2  # type: ignore[misc]

    def test_invalid_fields(self) -> None:
        cases = [
            ("", "w1", 1, 0, 1),
            (" db", "w1", 1, 0, 1),
            ("db", None, 1, 0, 1),
            ("db", "w1", 0, 0, 1),
            ("db", "w1", True, 0, 1),
            ("db", "w1", 1, -1, 1),
            ("db", "w1", 1, 0, 1.5),
            ("db", "w1", 1, 5, 5),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(LeaseError):
                Lease(*args)  # type: ignore[arg-type]


class TestGrant(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()

    def test_empty_table(self) -> None:
        self.assertEqual(self.table.active(0), ())
        self.assertEqual(self.table.sweep(0), ())
        self.assertEqual(self.table.to_records(), [])
        self.assertIsNone(self.table.get("db", 0))

    def test_grant_issues_increasing_tokens(self) -> None:
        first = self.table.grant("db", "w1", now=0, ttl=10)
        second = self.table.grant("cache", "w2", now=1, ttl=1)
        self.assertEqual(first, Lease("db", "w1", 1, 0, 10))
        self.assertEqual(second, Lease("cache", "w2", 2, 1, 2))
        self.assertEqual(self.table.get("db", 5), first)

    def test_conflict_while_active(self) -> None:
        self.table.grant("db", "w1", now=0, ttl=10)
        for holder in ("w1", "w2"):
            with self.subTest(holder=holder), self.assertRaises(LeaseConflictError):
                self.table.grant("db", holder, now=9, ttl=5)

    def test_regrant_after_expiry_gets_new_token(self) -> None:
        self.table.grant("db", "w1", now=0, ttl=10)
        lease = self.table.grant("db", "w2", now=10, ttl=3)
        self.assertEqual(lease, Lease("db", "w2", 2, 10, 13))

    def test_invalid_arguments(self) -> None:
        cases = [
            ("", "w1", 0, 1),
            ("db", "", 0, 1),
            ("db", "w1", -1, 1),
            ("db", "w1", 0, 0),
            ("db", "w1", 0, False),
            ("db", "w1", "0", 1),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(LeaseError):
                self.table.grant(*args)  # type: ignore[arg-type]
        self.assertEqual(self.table.to_records(), [])


class TestRenewReleaseFence(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("db", "w1", now=0, ttl=10)

    def test_renew_keeps_token_and_extends(self) -> None:
        renewed = self.table.renew("db", "w1", self.lease.token, now=9, ttl=10)
        self.assertEqual(renewed, Lease("db", "w1", 1, 0, 19))
        self.assertEqual(self.table.get("db", 18), renewed)

    def test_renew_rejects_wrong_holder_token_or_expired(self) -> None:
        cases = [
            ("w2", 1, 5),
            ("w1", 2, 5),
            ("w1", 1, 10),
        ]
        for holder, token, now in cases:
            with self.subTest(holder=holder, token=token, now=now):
                with self.assertRaises(StaleTokenError):
                    self.table.renew("db", holder, token, now=now, ttl=5)
        with self.assertRaises(LeaseError):
            self.table.renew("db", "w1", 1, now=5, ttl=0)
        with self.assertRaises(StaleTokenError):
            self.table.renew("missing", "w1", 1, now=5, ttl=5)

    def test_release(self) -> None:
        self.assertEqual(self.table.release("db", "w1", 1, now=3), self.lease)
        self.assertIsNone(self.table.get("db", 3))
        with self.assertRaises(StaleTokenError):
            self.table.release("db", "w1", 1, now=3)

    def test_release_by_stale_holder_is_rejected(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.release("db", "w2", 1, now=3)
        self.assertEqual(self.table.get("db", 3), self.lease)

    def test_fencing_rejects_token_from_previous_grant(self) -> None:
        self.assertEqual(self.table.check_fence("db", 1, now=9), self.lease)
        newer = self.table.grant("db", "w2", now=10, ttl=5)
        with self.assertRaises(StaleTokenError):
            self.table.check_fence("db", 1, now=11)
        with self.assertRaises(StaleTokenError):
            self.table.renew("db", "w1", 1, now=11, ttl=5)
        self.assertEqual(self.table.check_fence("db", newer.token, now=11), newer)

    def test_fence_invalid_and_missing(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.check_fence("db", 1, now=10)
        with self.assertRaises(StaleTokenError):
            self.table.check_fence("db", 99, now=0)
        with self.assertRaises(LeaseError):
            self.table.check_fence("db", 0, now=0)
        with self.assertRaises(LeaseError):
            self.table.check_fence("db", 1, now=-1)


class TestSweepAndOrdering(unittest.TestCase):
    def build(self) -> LeaseTable:
        table = LeaseTable()
        table.grant("zeta", "w1", now=0, ttl=5)
        table.grant("alpha", "w2", now=0, ttl=10)
        table.grant("mid", "w3", now=0, ttl=5)
        return table

    def test_active_sorted_by_resource(self) -> None:
        table = self.build()
        self.assertEqual([lease.resource for lease in table.active(4)], ["alpha", "mid", "zeta"])
        self.assertEqual([lease.resource for lease in table.active(5)], ["alpha"])

    def test_sweep_removes_expired_in_order(self) -> None:
        table = self.build()
        self.assertEqual(table.sweep(4), ())
        swept = table.sweep(5)
        self.assertEqual([lease.resource for lease in swept], ["mid", "zeta"])
        self.assertEqual([r["resource"] for r in table.to_records()], ["alpha"])
        self.assertEqual(table.sweep(5), ())

    def test_sweep_does_not_reset_tokens(self) -> None:
        table = self.build()
        table.sweep(100)
        self.assertEqual(table.grant("zeta", "w1", now=100, ttl=1).token, 4)

    def test_deterministic(self) -> None:
        self.assertEqual(self.build().to_records(), self.build().to_records())

    def test_invalid_now(self) -> None:
        table = self.build()
        for now in (-1, None, 1.0, True):
            with self.subTest(now=now):
                with self.assertRaises(LeaseError):
                    table.sweep(now)  # type: ignore[arg-type]
                with self.assertRaises(LeaseError):
                    table.active(now)  # type: ignore[arg-type]


class TestRecords(unittest.TestCase):
    def test_round_trip_continues_tokens(self) -> None:
        table = LeaseTable()
        table.grant("b", "w1", now=0, ttl=5)
        table.grant("a", "w2", now=1, ttl=5)
        records = table.to_records()
        self.assertEqual(
            records,
            [
                {"resource": "a", "holder": "w2", "token": 2, "granted_at": 1, "expires_at": 6},
                {"resource": "b", "holder": "w1", "token": 1, "granted_at": 0, "expires_at": 5},
            ],
        )
        restored = LeaseTable.from_records(records)
        self.assertEqual(restored.to_records(), records)
        self.assertEqual(restored.grant("c", "w3", now=2, ttl=1).token, 3)

    def test_empty_records(self) -> None:
        table = LeaseTable.from_records([])
        self.assertEqual(table.grant("a", "w1", now=0, ttl=1).token, 1)

    def test_malformed_records(self) -> None:
        good = {"resource": "a", "holder": "w1", "token": 1, "granted_at": 0, "expires_at": 5}
        cases = {
            "not a mapping": [["a", "w1", 1, 0, 5]],
            "missing field": [{k: v for k, v in good.items() if k != "token"}],
            "unknown field": [{**good, "extra": 1}],
            "bad value": [{**good, "expires_at": 0}],
            "duplicate resource": [good, {**good, "token": 2}],
            "reused token": [good, {**good, "resource": "b"}],
        }
        for label, records in cases.items():
            with self.subTest(label), self.assertRaises(LeaseError):
                LeaseTable.from_records(records)  # type: ignore[arg-type]

    def test_error_message_lists_fields(self) -> None:
        with self.assertRaises(LeaseError) as ctx:
            LeaseTable.from_records([{"resource": "a", "extra": 1}])
        self.assertIn("'expires_at'", str(ctx.exception))
        self.assertIn("'extra'", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
