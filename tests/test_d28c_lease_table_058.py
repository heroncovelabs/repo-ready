import dataclasses
import unittest

from repo_ready.d28c_lease_table_058 import (
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
)


class TestLease(unittest.TestCase):
    def test_expiry_boundary(self) -> None:
        lease = Lease("db", "w1", 1, 10, 15)
        self.assertFalse(lease.is_expired(10))
        self.assertFalse(lease.is_expired(14))
        self.assertTrue(lease.is_expired(15))

    def test_frozen(self) -> None:
        lease = Lease("db", "w1", 1, 0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.token = 2  # type: ignore[misc]

    def test_record_round_trip(self) -> None:
        lease = Lease("db", "w1", 3, 0, 5)
        self.assertEqual(Lease(**lease.to_record()), lease)

    def test_invalid_fields(self) -> None:
        cases = [
            ("", "w1", 1, 0, 1),
            ("   ", "w1", 1, 0, 1),
            ("db", None, 1, 0, 1),
            ("db", "w1", 0, 0, 1),
            ("db", "w1", True, 0, 1),
            ("db", "w1", 1, -1, 1),
            ("db", "w1", 1, 0.0, 1),
            ("db", "w1", 1, 5, 5),
            ("db", "w1", 1, 5, 4),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(LeaseError):
                Lease(*args)  # type: ignore[arg-type]

    def test_is_expired_validates_now(self) -> None:
        with self.assertRaises(LeaseError):
            Lease("db", "w1", 1, 0, 1).is_expired(-1)


class TestGrant(unittest.TestCase):
    def test_grant_issues_increasing_tokens(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.last_token, 0)
        a = table.grant("db", "w1", now=0, ttl=10)
        b = table.grant("cache", "w2", now=1, ttl=5)
        self.assertEqual(a, Lease("db", "w1", 1, 0, 10))
        self.assertEqual(b, Lease("cache", "w2", 2, 1, 6))
        self.assertEqual(table.last_token, 2)

    def test_active_lease_conflicts_even_for_same_holder(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 10)
        for holder in ("w1", "w2"):
            with self.subTest(holder=holder), self.assertRaises(LeaseConflictError):
                table.grant("db", holder, 9, 10)
        self.assertEqual(table.last_token, 1)

    def test_regrant_after_expiry_gets_new_token(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 10)
        lease = table.grant("db", "w2", 10, 3)
        self.assertEqual(lease, Lease("db", "w2", 2, 10, 13))

    def test_minimum_ttl(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", 0, 1)
        self.assertEqual(table.active(0), (lease,))
        self.assertEqual(table.active(1), ())

    def test_invalid_arguments(self) -> None:
        table = LeaseTable()
        cases = [
            ("", "w1", 0, 1),
            ("db", "", 0, 1),
            ("db", "w1", -1, 1),
            ("db", "w1", 0, 0),
            ("db", "w1", 0, -5),
            ("db", "w1", 0, 1.5),
            ("db", "w1", False, 1),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(LeaseError):
                table.grant(*args)  # type: ignore[arg-type]
        self.assertEqual((table.last_token, table.to_records()), (0, []))


class TestRenewReleaseFencing(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("db", "w1", 0, 10)

    def test_renew_extends_and_keeps_token(self) -> None:
        renewed = self.table.renew("db", self.lease.token, now=8, ttl=10)
        self.assertEqual(renewed, Lease("db", "w1", 1, 0, 18))
        self.assertEqual(self.table.check_token("db", 1, 17), renewed)

    def test_renew_can_shorten(self) -> None:
        renewed = self.table.renew("db", 1, now=2, ttl=1)
        self.assertEqual(renewed.expires_at, 3)

    def test_renew_after_expiry_is_stale(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("db", 1, now=10, ttl=5)

    def test_renew_with_wrong_token_or_resource(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("db", 2, now=1, ttl=5)
        with self.assertRaises(StaleTokenError):
            self.table.renew("cache", 1, now=1, ttl=5)

    def test_renew_invalid_ttl(self) -> None:
        with self.assertRaises(LeaseError):
            self.table.renew("db", 1, now=1, ttl=0)

    def test_release(self) -> None:
        self.assertEqual(self.table.release("db", 1, 5), self.lease)
        self.assertEqual(self.table.active(5), ())
        with self.assertRaises(StaleTokenError):
            self.table.release("db", 1, 5)
        self.assertEqual(self.table.grant("db", "w2", 5, 1).token, 2)

    def test_stale_token_fenced_after_regrant(self) -> None:
        newer = self.table.grant("db", "w2", 12, 10)
        self.assertEqual(self.table.check_token("db", newer.token, 12), newer)
        with self.assertRaises(StaleTokenError) as ctx:
            self.table.check_token("db", self.lease.token, 12)
        self.assertIsInstance(ctx.exception, LeaseError)
        self.assertEqual(str(ctx.exception), "token 1 is not active for resource 'db'")

    def test_check_token_expiry_boundary(self) -> None:
        self.assertEqual(self.table.check_token("db", 1, 9), self.lease)
        with self.assertRaises(StaleTokenError):
            self.table.check_token("db", 1, 10)

    def test_check_token_invalid_arguments(self) -> None:
        for args in [("", 1, 0), ("db", 0, 0), ("db", "1", 0), ("db", 1, -1)]:
            with self.subTest(args=args), self.assertRaises(LeaseError) as ctx:
                self.table.check_token(*args)  # type: ignore[arg-type]
            self.assertNotIsInstance(ctx.exception, StaleTokenError)


class TestSweepAndListing(unittest.TestCase):
    def test_empty_table(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.sweep(0), ())
        self.assertEqual(table.active(0), ())
        self.assertEqual(table.to_records(), [])

    def test_sweep_removes_expired_sorted_by_resource(self) -> None:
        table = LeaseTable()
        c = table.grant("c", "w1", 0, 5)
        a = table.grant("a", "w2", 0, 5)
        b = table.grant("b", "w3", 0, 6)
        self.assertEqual(table.active(4), (a, b, c))
        self.assertEqual(table.sweep(4), ())
        self.assertEqual(table.sweep(5), (a, c))
        self.assertEqual(table.to_records(), [b.to_record()])
        self.assertEqual(table.sweep(5), ())

    def test_expired_lease_listed_in_records_until_swept(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", 0, 1)
        self.assertEqual(table.active(1), ())
        self.assertEqual(table.to_records(), [lease.to_record()])

    def test_sweep_invalid_now(self) -> None:
        with self.assertRaises(LeaseError):
            LeaseTable().sweep(-1)
        with self.assertRaises(LeaseError):
            LeaseTable().active("0")  # type: ignore[arg-type]

    def test_deterministic_sequence(self) -> None:
        def run() -> list[dict[str, object]]:
            table = LeaseTable()
            for i, name in enumerate(["z", "m", "a"]):
                table.grant(name, f"w{i}", i, 3)
            table.sweep(4)
            table.grant("z", "w9", 4, 2)
            return table.to_records()

        self.assertEqual(run(), run())
        self.assertEqual([r["resource"] for r in run()], ["a", "z"])


class TestRecords(unittest.TestCase):
    def test_round_trip_and_token_continuation(self) -> None:
        table = LeaseTable()
        table.grant("b", "w1", 0, 10)
        table.grant("a", "w2", 0, 10)
        loaded = LeaseTable.from_records(table.to_records())
        self.assertEqual(loaded.to_records(), table.to_records())
        self.assertEqual(loaded.last_token, 2)
        self.assertEqual(loaded.grant("c", "w3", 0, 1).token, 3)

    def test_empty_records(self) -> None:
        table = LeaseTable.from_records([])
        self.assertEqual((table.last_token, table.to_records()), (0, []))

    def test_malformed_records(self) -> None:
        good = {"resource": "db", "holder": "w1", "token": 1, "granted_at": 0, "expires_at": 5}
        cases = {
            "not a mapping": ["db"],
            "missing field": [{k: v for k, v in good.items() if k != "holder"}],
            "unknown field": [{**good, "extra": 1}],
            "bad value": [{**good, "token": "1"}],
            "bad interval": [{**good, "expires_at": 0}],
            "duplicate resource": [good, {**good, "token": 2}],
            "duplicate token": [good, {**good, "resource": "cache"}],
        }
        for label, records in cases.items():
            with self.subTest(label), self.assertRaises(LeaseError):
                LeaseTable.from_records(records)  # type: ignore[arg-type]

    def test_error_names_record_index(self) -> None:
        good = {"resource": "db", "holder": "w1", "token": 1, "granted_at": 0, "expires_at": 5}
        with self.assertRaises(LeaseError) as ctx:
            LeaseTable.from_records([good, {**good, "resource": "x", "holder": " "}])
        self.assertEqual(str(ctx.exception), "record 1: holder must be a non-empty string")
        with self.assertRaises(LeaseError) as ctx:
            LeaseTable.from_records([{**good, "extra": 1}])
        self.assertEqual(
            str(ctx.exception), "record 0 has missing fields [] and unknown fields ['extra']"
        )


if __name__ == "__main__":
    unittest.main()
