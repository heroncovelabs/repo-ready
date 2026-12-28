import dataclasses
import unittest

from repo_ready.d28c_lease_table_138 import (
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
    lease_from_record,
)


def record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {"resource": "queue-a", "holder": "w1", "token": 3, "expires_at": 50}
    base.update(overrides)
    return base


class TestGrant(unittest.TestCase):
    def test_grant_issues_increasing_tokens(self) -> None:
        table = LeaseTable()
        first = table.grant("queue-a", "w1", now=0, ttl=10)
        second = table.grant("queue-b", "w2", now=1, ttl=5)
        self.assertEqual(first, Lease("queue-a", "w1", 1, 10))
        self.assertEqual(second, Lease("queue-b", "w2", 2, 6))

    def test_active_lease_conflicts_for_any_holder(self) -> None:
        table = LeaseTable()
        table.grant("queue-a", "w1", now=0, ttl=10)
        for holder in ("w1", "w2"):
            with self.assertRaises(LeaseConflictError):
                table.grant("queue-a", holder, now=9, ttl=10)

    def test_expiry_boundary_allows_regrant_with_new_token(self) -> None:
        table = LeaseTable()
        table.grant("queue-a", "w1", now=0, ttl=10)
        lease = table.grant("queue-a", "w2", now=10, ttl=1)
        self.assertEqual(lease, Lease("queue-a", "w2", 2, 11))
        self.assertEqual(table.leases(), (lease,))

    def test_lease_is_frozen(self) -> None:
        lease = LeaseTable().grant("queue-a", "w1", now=0, ttl=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.token = 9  # type: ignore[misc]


class TestRenewAndRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("queue-a", "w1", now=0, ttl=10)

    def test_renew_extends_and_keeps_token(self) -> None:
        renewed = self.table.renew("queue-a", "w1", self.lease.token, now=5, ttl=10)
        self.assertEqual(renewed, Lease("queue-a", "w1", 1, 15))
        self.assertEqual(self.table.leases(), (renewed,))

    def test_renew_never_shortens(self) -> None:
        renewed = self.table.renew("queue-a", "w1", 1, now=2, ttl=1)
        self.assertEqual(renewed.expires_at, 10)

    def test_renew_rejects_wrong_holder_token_or_expired(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("queue-a", "w2", 1, now=1, ttl=5)
        with self.assertRaises(StaleTokenError):
            self.table.renew("queue-a", "w1", 2, now=1, ttl=5)
        with self.assertRaises(StaleTokenError):
            self.table.renew("queue-b", "w1", 1, now=1, ttl=5)
        with self.assertRaises(StaleTokenError):
            self.table.renew("queue-a", "w1", 1, now=10, ttl=5)

    def test_release_removes_lease(self) -> None:
        self.assertEqual(self.table.release("queue-a", "w1", 1, now=3), self.lease)
        self.assertEqual(self.table.leases(), ())
        with self.assertRaises(StaleTokenError):
            self.table.release("queue-a", "w1", 1, now=3)

    def test_release_with_stale_token_keeps_lease(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.release("queue-a", "w2", 1, now=3)
        self.assertEqual(self.table.leases(), (self.lease,))


class TestFencing(unittest.TestCase):
    def test_old_token_is_fenced_after_regrant(self) -> None:
        table = LeaseTable()
        old = table.grant("queue-a", "w1", now=0, ttl=5)
        self.assertEqual(table.check_fence("queue-a", old.token, now=4), old)
        new = table.grant("queue-a", "w2", now=5, ttl=5)
        with self.assertRaises(StaleTokenError):
            table.check_fence("queue-a", old.token, now=6)
        self.assertEqual(table.check_fence("queue-a", new.token, now=6), new)

    def test_expired_or_missing_lease_is_fenced(self) -> None:
        table = LeaseTable()
        table.grant("queue-a", "w1", now=0, ttl=5)
        with self.assertRaises(StaleTokenError):
            table.check_fence("queue-a", 1, now=5)
        with self.assertRaises(StaleTokenError):
            table.check_fence("missing", 1, now=5)

    def test_stale_token_error_is_lease_error(self) -> None:
        self.assertTrue(issubclass(StaleTokenError, LeaseError))
        self.assertTrue(issubclass(LeaseConflictError, LeaseError))
        self.assertTrue(issubclass(LeaseError, ValueError))


class TestSweep(unittest.TestCase):
    def test_empty_table(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.sweep(0), ())
        self.assertEqual(table.leases(), ())
        self.assertEqual(table.to_records(), [])

    def test_sweep_orders_by_expiry_then_resource(self) -> None:
        table = LeaseTable()
        c = table.grant("c", "w1", now=0, ttl=5)
        a = table.grant("a", "w2", now=0, ttl=5)
        b = table.grant("b", "w3", now=0, ttl=3)
        keep = table.grant("d", "w4", now=0, ttl=6)
        self.assertEqual(table.sweep(5), (b, a, c))
        self.assertEqual(table.leases(), (keep,))
        self.assertEqual(table.sweep(5), ())

    def test_leases_sorted_by_resource(self) -> None:
        table = LeaseTable()
        for name in ("zeta", "alpha", "mid"):
            table.grant(name, "w1", now=0, ttl=1)
        self.assertEqual([lease.resource for lease in table.leases()], ["alpha", "mid", "zeta"])


class TestRecords(unittest.TestCase):
    def test_round_trip_and_token_continuation(self) -> None:
        records = [record(resource="b", token=7), record(resource="a", token=2, holder="w9")]
        table = LeaseTable.from_records(records)
        self.assertEqual(table.to_records(), [records[1], records[0]])
        self.assertEqual(table.grant("c", "w1", now=0, ttl=1).token, 8)

    def test_empty_records(self) -> None:
        self.assertEqual(LeaseTable.from_records([]).leases(), ())

    def test_lease_from_record(self) -> None:
        self.assertEqual(lease_from_record(record()), Lease("queue-a", "w1", 3, 50))

    def test_malformed_records(self) -> None:
        bad = [
            None,
            ["resource", "holder"],
            {k: v for k, v in record().items() if k != "token"},
            record(extra=1),
            record(resource=""),
            record(resource=" padded"),
            record(holder=5),
            record(token=0),
            record(token=True),
            record(token="3"),
            record(expires_at=-1),
            record(expires_at=1.5),
        ]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(LeaseError):
                lease_from_record(item)

    def test_duplicate_resource_or_token_rejected(self) -> None:
        with self.assertRaises(LeaseError):
            LeaseTable.from_records([record(), record(token=4)])
        with self.assertRaises(LeaseError):
            LeaseTable.from_records([record(), record(resource="other")])

    def test_records_must_be_iterable_of_records(self) -> None:
        for bad in (None, "abc", record(), 5):
            with self.subTest(bad=bad), self.assertRaises(LeaseError):
                LeaseTable.from_records(bad)  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()

    def test_invalid_grant_arguments(self) -> None:
        cases = [
            ("", "w1", 0, 1),
            ("a", "", 0, 1),
            ("a", None, 0, 1),
            ("a", "w1", -1, 1),
            ("a", "w1", 0, 0),
            ("a", "w1", 0, True),
            ("a", "w1", 1.0, 1),
        ]
        for resource, holder, now, ttl in cases:
            with self.subTest(case=(resource, holder, now, ttl)), self.assertRaises(LeaseError):
                self.table.grant(resource, holder, now=now, ttl=ttl)  # type: ignore[arg-type]
        self.assertEqual(self.table.leases(), ())

    def test_invalid_token_arguments(self) -> None:
        self.table.grant("a", "w1", now=0, ttl=5)
        with self.assertRaises(LeaseError):
            self.table.renew("a", "w1", 0, now=1, ttl=1)
        with self.assertRaises(LeaseError):
            self.table.release("a", "w1", "1", now=1)  # type: ignore[arg-type]
        with self.assertRaises(LeaseError):
            self.table.check_fence("a", -1, now=1)

    def test_clock_must_not_move_backwards(self) -> None:
        self.table.grant("a", "w1", now=10, ttl=5)
        with self.assertRaises(LeaseError):
            self.table.sweep(9)
        self.assertEqual(self.table.sweep(10), ())

    def test_deterministic_sequence(self) -> None:
        def run() -> list[dict[str, object]]:
            table = LeaseTable()
            table.grant("x", "w1", now=0, ttl=4)
            table.grant("y", "w2", now=1, ttl=2)
            table.sweep(3)
            table.grant("y", "w3", now=3, ttl=2)
            table.renew("x", "w1", 1, now=3, ttl=5)
            return table.to_records()

        self.assertEqual(run(), run())
        self.assertEqual(
            run(),
            [
                {"resource": "x", "holder": "w1", "token": 1, "expires_at": 8},
                {"resource": "y", "holder": "w3", "token": 3, "expires_at": 5},
            ],
        )


if __name__ == "__main__":
    unittest.main()
