import dataclasses
import unittest

from repo_ready.d28c_lease_table_098 import (
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
)


def record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "resource": "queue/a",
        "holder": "worker-1",
        "token": 3,
        "granted_at": 10,
        "expires_at": 20,
    }
    base.update(overrides)
    return base


class TestGrant(unittest.TestCase):
    def test_grant_on_empty_table(self) -> None:
        table = LeaseTable()
        lease = table.grant("queue/a", "worker-1", now=100, ttl=30)
        self.assertEqual(lease, Lease("queue/a", "worker-1", 1, 100, 130))
        self.assertEqual(table.leases(), (lease,))
        self.assertIs(table.get("queue/a", 129), lease)

    def test_active_lease_blocks_other_grants(self) -> None:
        table = LeaseTable()
        table.grant("queue/a", "worker-1", now=0, ttl=10)
        for holder in ("worker-1", "worker-2"):
            with self.assertRaises(LeaseConflictError) as ctx:
                table.grant("queue/a", holder, now=9, ttl=10)
            self.assertIn("'worker-1'", str(ctx.exception))

    def test_grant_allowed_exactly_at_expiry_with_new_token(self) -> None:
        table = LeaseTable()
        table.grant("queue/a", "worker-1", now=0, ttl=10)
        lease = table.grant("queue/a", "worker-2", now=10, ttl=5)
        self.assertEqual(lease, Lease("queue/a", "worker-2", 2, 10, 15))

    def test_tokens_are_per_resource(self) -> None:
        table = LeaseTable()
        a = table.grant("queue/a", "worker-1", now=0, ttl=1)
        b = table.grant("queue/b", "worker-1", now=0, ttl=1)
        self.assertEqual((a.token, b.token), (1, 1))

    def test_tokens_not_reused_after_release(self) -> None:
        table = LeaseTable()
        first = table.grant("queue/a", "worker-1", now=0, ttl=10)
        table.release("queue/a", "worker-1", first.token)
        self.assertEqual(table.grant("queue/a", "worker-2", now=1, ttl=10).token, 2)

    def test_minimum_ttl(self) -> None:
        lease = LeaseTable().grant("r", "w", now=0, ttl=1)
        self.assertTrue(lease.is_active(0))
        self.assertFalse(lease.is_active(1))

    def test_lease_is_frozen(self) -> None:
        lease = LeaseTable().grant("r", "w", now=0, ttl=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.holder = "other"  # type: ignore[misc]


class TestRenewAndRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("queue/a", "worker-1", now=0, ttl=10)

    def test_renew_extends_from_now_and_keeps_token(self) -> None:
        renewed = self.table.renew("queue/a", "worker-1", self.lease.token, now=9, ttl=10)
        self.assertEqual(renewed, Lease("queue/a", "worker-1", 1, 0, 19))
        self.assertEqual(self.table.leases(), (renewed,))

    def test_renew_at_expiry_fails(self) -> None:
        with self.assertRaisesRegex(LeaseError, "expired at 10"):
            self.table.renew("queue/a", "worker-1", 1, now=10, ttl=10)

    def test_renew_by_other_holder_fails(self) -> None:
        with self.assertRaisesRegex(LeaseError, "not held by 'worker-2'"):
            self.table.renew("queue/a", "worker-2", 1, now=1, ttl=10)

    def test_renew_with_stale_token_is_fenced(self) -> None:
        self.table.grant("queue/a", "worker-2", now=10, ttl=10)
        with self.assertRaises(StaleTokenError):
            self.table.renew("queue/a", "worker-1", 1, now=11, ttl=10)

    def test_renew_unknown_resource(self) -> None:
        with self.assertRaisesRegex(LeaseError, "never issued"):
            self.table.renew("queue/zzz", "worker-1", 1, now=1, ttl=10)

    def test_release_returns_lease_and_frees_resource(self) -> None:
        self.assertEqual(self.table.release("queue/a", "worker-1", 1), self.lease)
        self.assertEqual(self.table.leases(), ())
        self.assertIsNone(self.table.get("queue/a", 1))

    def test_double_release_fails(self) -> None:
        self.table.release("queue/a", "worker-1", 1)
        with self.assertRaisesRegex(LeaseError, "has no lease"):
            self.table.release("queue/a", "worker-1", 1)

    def test_release_by_other_holder_fails(self) -> None:
        with self.assertRaises(LeaseError):
            self.table.release("queue/a", "worker-2", 1)
        self.assertEqual(self.table.leases(), (self.lease,))


class TestSweepAndListing(unittest.TestCase):
    def test_sweep_empty_table(self) -> None:
        self.assertEqual(LeaseTable().sweep(0), ())

    def test_sweep_removes_expired_in_resource_order(self) -> None:
        table = LeaseTable()
        table.grant("c", "w", now=0, ttl=5)
        table.grant("a", "w", now=0, ttl=5)
        keep = table.grant("b", "w", now=0, ttl=6)
        swept = table.sweep(5)
        self.assertEqual([lease.resource for lease in swept], ["a", "c"])
        self.assertEqual(table.leases(), (keep,))
        self.assertEqual(table.sweep(5), ())

    def test_active_and_leases_are_sorted(self) -> None:
        table = LeaseTable()
        for resource, ttl in (("z", 1), ("m", 9), ("a", 9)):
            table.grant(resource, "w", now=0, ttl=ttl)
        self.assertEqual([lease.resource for lease in table.leases()], ["a", "m", "z"])
        self.assertEqual([lease.resource for lease in table.active(1)], ["a", "m"])
        self.assertIsNone(table.get("z", 1))

    def test_swept_token_stays_fenced(self) -> None:
        table = LeaseTable()
        table.grant("r", "w", now=0, ttl=1)
        table.sweep(1)
        table.check_fence("r", 1)
        table.grant("r", "w", now=2, ttl=1)
        with self.assertRaises(StaleTokenError):
            table.check_fence("r", 1)


class TestFence(unittest.TestCase):
    def test_current_token_passes(self) -> None:
        table = LeaseTable()
        table.grant("r", "w", now=0, ttl=1)
        self.assertIsNone(table.check_fence("r", 1))

    def test_stale_token_is_value_error(self) -> None:
        table = LeaseTable()
        table.grant("r", "w1", now=0, ttl=1)
        table.grant("r", "w2", now=1, ttl=1)
        with self.assertRaises(StaleTokenError) as ctx:
            table.check_fence("r", 1)
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertEqual(str(ctx.exception), "token 1 for 'r' is superseded by 2")

    def test_future_or_unknown_token_rejected(self) -> None:
        table = LeaseTable()
        with self.assertRaisesRegex(LeaseError, "never issued"):
            table.check_fence("r", 1)
        table.grant("r", "w", now=0, ttl=1)
        with self.assertRaisesRegex(LeaseError, "never issued"):
            table.check_fence("r", 2)


class TestRecords(unittest.TestCase):
    def test_empty_records(self) -> None:
        table = LeaseTable.from_records([])
        self.assertEqual((table.leases(), table.to_records()), ((), []))

    def test_round_trip_is_sorted(self) -> None:
        records = [record(resource="b"), record(resource="a", token=1)]
        table = LeaseTable.from_records(records)
        self.assertEqual([r["resource"] for r in table.to_records()], ["a", "b"])
        self.assertEqual(LeaseTable.from_records(table.to_records()).to_records(), table.to_records())

    def test_loaded_tokens_continue_sequence(self) -> None:
        table = LeaseTable.from_records([record()])
        with self.assertRaises(StaleTokenError):
            table.check_fence("queue/a", 2)
        self.assertEqual(table.grant("queue/a", "worker-2", now=20, ttl=1).token, 4)

    def test_malformed_records(self) -> None:
        cases = {
            "not a mapping": ["queue/a"],
            "missing field": [{k: v for k, v in record().items() if k != "holder"}],
            "extra field": [record(note="x")],
            "empty resource": [record(resource="")],
            "padded holder": [record(holder=" worker-1")],
            "non-string holder": [record(holder=7)],
            "zero token": [record(token=0)],
            "bool token": [record(token=True)],
            "float time": [record(granted_at=1.5)],
            "negative time": [record(granted_at=-1)],
            "zero-length lease": [record(expires_at=10)],
            "duplicate resource": [record(), record(holder="worker-2")],
        }
        for label, records in cases.items():
            with self.subTest(label), self.assertRaises(LeaseError):
                LeaseTable.from_records(records)  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def test_invalid_arguments(self) -> None:
        table = LeaseTable()
        table.grant("r", "w", now=0, ttl=5)
        calls = {
            "empty resource": lambda: table.grant("", "w", 0, 1),
            "non-string resource": lambda: table.grant(None, "w", 0, 1),  # type: ignore[arg-type]
            "blank holder": lambda: table.grant("x", "  ", 0, 1),
            "zero ttl": lambda: table.grant("x", "w", 0, 0),
            "bool ttl": lambda: table.grant("x", "w", 0, True),
            "negative now": lambda: table.grant("x", "w", -1, 1),
            "string now": lambda: table.active("0"),  # type: ignore[arg-type]
            "sweep negative": lambda: table.sweep(-1),
            "renew zero ttl": lambda: table.renew("r", "w", 1, 1, 0),
            "fence zero token": lambda: table.check_fence("r", 0),
            "fence bad resource": lambda: table.check_fence(" r", 1),
            "release bad holder": lambda: table.release("r", "", 1),
        }
        for label, call in calls.items():
            with self.subTest(label), self.assertRaises(LeaseError):
                call()
        self.assertEqual(len(table.leases()), 1)


if __name__ == "__main__":
    unittest.main()
