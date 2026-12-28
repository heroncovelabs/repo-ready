import dataclasses
import unittest

from repo_ready.d28c_lease_table_218 import (
    RECORD_FIELDS,
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
)


def record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "resource": "queue-a",
        "holder": "worker-1",
        "token": 3,
        "granted_at": 10,
        "expires_at": 20,
    }
    base.update(overrides)
    return base


class TestGrant(unittest.TestCase):
    def test_grant_returns_lease_with_expiry(self) -> None:
        lease = LeaseTable().grant("queue-a", "worker-1", now=5, ttl=10)
        self.assertEqual(lease, Lease("queue-a", "worker-1", 1, 5, 15))

    def test_tokens_strictly_increase_across_resources(self) -> None:
        table = LeaseTable()
        tokens = [table.grant(name, "w", 0, 1).token for name in ("b", "a", "c")]
        self.assertEqual(tokens, [1, 2, 3])

    def test_active_lease_conflicts_even_for_same_holder(self) -> None:
        table = LeaseTable()
        table.grant("queue-a", "worker-1", 0, 10)
        for holder in ("worker-1", "worker-2"):
            with self.assertRaises(LeaseConflictError):
                table.grant("queue-a", holder, 9, 10)

    def test_expired_lease_can_be_regranted_at_boundary(self) -> None:
        table = LeaseTable()
        first = table.grant("queue-a", "worker-1", 0, 10)
        second = table.grant("queue-a", "worker-2", 10, 5)
        self.assertEqual(second, Lease("queue-a", "worker-2", first.token + 1, 10, 15))

    def test_lease_is_frozen(self) -> None:
        lease = LeaseTable().grant("queue-a", "worker-1", 0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.token = 99  # type: ignore[misc]

    def test_invalid_arguments(self) -> None:
        table = LeaseTable()
        cases = [
            ("", "w", 0, 1),
            (" a", "w", 0, 1),
            ("a", "", 0, 1),
            ("a", None, 0, 1),
            ("a", "w", -1, 1),
            ("a", "w", 1.5, 1),
            ("a", "w", True, 1),
            ("a", "w", 0, 0),
            ("a", "w", 0, "5"),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(LeaseError):
                table.grant(*args)  # type: ignore[arg-type]
        self.assertEqual(table.active(0), ())

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(LeaseError, ValueError))
        self.assertTrue(issubclass(LeaseConflictError, LeaseError))
        self.assertTrue(issubclass(StaleTokenError, LeaseError))


class TestRenewReleaseFencing(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("queue-a", "worker-1", 0, 10)

    def test_renew_keeps_token_and_extends_expiry(self) -> None:
        renewed = self.table.renew("queue-a", self.lease.token, now=9, ttl=10)
        self.assertEqual(renewed, Lease("queue-a", "worker-1", 1, 0, 19))
        self.assertEqual(self.table.get("queue-a", 18), renewed)

    def test_renew_after_expiry_is_stale(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("queue-a", self.lease.token, now=10, ttl=5)

    def test_stale_token_fenced_after_regrant_to_same_holder(self) -> None:
        newer = self.table.grant("queue-a", "worker-1", 10, 10)
        with self.assertRaises(StaleTokenError):
            self.table.check("queue-a", self.lease.token, 11)
        self.assertEqual(self.table.check("queue-a", newer.token, 11), newer)

    def test_unknown_resource_or_token_is_stale(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.check("queue-b", self.lease.token, 0)
        with self.assertRaises(StaleTokenError):
            self.table.check("queue-a", self.lease.token + 1, 0)

    def test_release_removes_lease(self) -> None:
        self.assertEqual(self.table.release("queue-a", self.lease.token, 5), self.lease)
        self.assertIsNone(self.table.get("queue-a", 5))
        with self.assertRaises(StaleTokenError):
            self.table.release("queue-a", self.lease.token, 5)
        self.assertEqual(self.table.grant("queue-a", "worker-2", 5, 1).token, 2)

    def test_invalid_fencing_arguments(self) -> None:
        for token, now in ((0, 0), (True, 0), ("1", 0), (1, -1), (1, None)):
            with self.subTest(token=token, now=now), self.assertRaises(LeaseError):
                self.table.check("queue-a", token, now)  # type: ignore[arg-type]
        with self.assertRaises(LeaseError):
            self.table.renew("queue-a", self.lease.token, 0, ttl=0)
        with self.assertRaises(LeaseError):
            self.table.get("", 0)
        with self.assertRaises(LeaseError):
            self.table.get("queue-b", -1)


class TestListingAndSweep(unittest.TestCase):
    def test_empty_table(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.active(0), ())
        self.assertEqual(table.sweep(0), ())
        self.assertEqual(table.to_records(), [])
        self.assertIsNone(table.get("queue-a", 0))

    def test_active_sorted_by_resource(self) -> None:
        table = LeaseTable()
        for name in ("c", "a", "b"):
            table.grant(name, "w", 0, 5)
        self.assertEqual([lease.resource for lease in table.active(4)], ["a", "b", "c"])
        self.assertEqual(table.active(5), ())

    def test_sweep_returns_expired_sorted_and_removes_them(self) -> None:
        table = LeaseTable()
        table.grant("z", "w", 0, 3)
        table.grant("b", "w", 0, 5)
        table.grant("a", "w", 0, 5)
        keep = table.grant("k", "w", 0, 6)
        swept = table.sweep(5)
        self.assertEqual([(lease.expires_at, lease.resource) for lease in swept], [(3, "z"), (5, "a"), (5, "b")])
        self.assertEqual(table.active(5), (keep,))
        self.assertEqual(table.sweep(5), ())

    def test_sweep_rejects_invalid_now(self) -> None:
        with self.assertRaises(LeaseError):
            LeaseTable().sweep(-1)


class TestRecords(unittest.TestCase):
    def test_round_trip_sorted_and_continues_tokens(self) -> None:
        records = [record(resource="b", token=7), record(resource="a", token=2)]
        table = LeaseTable.from_records(records)
        self.assertEqual([r["resource"] for r in table.to_records()], ["a", "b"])
        self.assertEqual(table.to_records()[0], record(resource="a", token=2))
        self.assertEqual(table.grant("c", "w", 0, 1).token, 8)
        self.assertEqual(tuple(table.to_records()[0]), RECORD_FIELDS)

    def test_empty_records(self) -> None:
        table = LeaseTable.from_records([])
        self.assertEqual(table.to_records(), [])
        self.assertEqual(table.grant("a", "w", 0, 1).token, 1)

    def test_loaded_expired_leases_are_swept(self) -> None:
        table = LeaseTable.from_records([record()])
        self.assertEqual(table.sweep(20), (Lease("queue-a", "worker-1", 3, 10, 20),))

    def test_malformed_records(self) -> None:
        missing = record()
        del missing["holder"]
        cases = {
            "not a mapping": [["queue-a"]],
            "missing field": [missing],
            "extra field": [record(note="x")],
            "blank resource": [record(resource="")],
            "non-string holder": [record(holder=7)],
            "zero token": [record(token=0)],
            "bool token": [record(token=True)],
            "negative granted_at": [record(granted_at=-1)],
            "float expires_at": [record(expires_at=20.0)],
            "expiry not after grant": [record(expires_at=10)],
            "duplicate resource": [record(token=1), record(token=2)],
            "duplicate token": [record(resource="a"), record(resource="b")],
        }
        for label, records in cases.items():
            with self.subTest(label), self.assertRaises(LeaseError):
                LeaseTable.from_records(records)  # type: ignore[arg-type]

    def test_error_names_record_index(self) -> None:
        with self.assertRaises(LeaseError) as ctx:
            LeaseTable.from_records([record(resource="a"), record(resource="b", token=0)])
        self.assertEqual(str(ctx.exception), "record 1 token must be an integer >= 1")


if __name__ == "__main__":
    unittest.main()
