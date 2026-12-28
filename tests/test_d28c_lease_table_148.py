import json
import unittest

from repo_ready.d28c_lease_table_148 import (
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
    load_leases,
)


def record(**overrides) -> dict:
    base = {"resource": "queue-a", "holder": "worker-1", "token": 3, "granted_at": 10, "expires_at": 20}
    base.update(overrides)
    return base


class TestGrant(unittest.TestCase):
    def test_grant_issues_first_token(self) -> None:
        lease = LeaseTable().grant("queue-a", "worker-1", now=0, ttl=30)
        self.assertEqual(lease, Lease(resource="queue-a", token=1, holder="worker-1", granted_at=0, expires_at=30))

    def test_active_lease_conflicts_even_for_same_holder(self) -> None:
        table = LeaseTable()
        table.grant("queue-a", "worker-1", now=0, ttl=10)
        for holder in ("worker-1", "worker-2"):
            with self.subTest(holder=holder), self.assertRaises(LeaseConflictError):
                table.grant("queue-a", holder, now=9, ttl=5)

    def test_expired_lease_is_replaced_with_higher_token(self) -> None:
        table = LeaseTable()
        table.grant("queue-a", "worker-1", now=0, ttl=10)
        lease = table.grant("queue-a", "worker-2", now=10, ttl=5)
        self.assertEqual((lease.holder, lease.token, lease.expires_at), ("worker-2", 2, 15))

    def test_tokens_are_per_resource(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.grant("a", "w", now=0, ttl=1).token, 1)
        self.assertEqual(table.grant("b", "w", now=0, ttl=1).token, 1)
        self.assertEqual(table.grant("a", "w", now=1, ttl=1).token, 2)

    def test_tokens_keep_increasing_after_release_and_sweep(self) -> None:
        table = LeaseTable()
        first = table.grant("a", "w", now=0, ttl=5)
        table.release("a", "w", first.token, now=1)
        second = table.grant("a", "w", now=1, ttl=5)
        table.sweep(now=6)
        self.assertEqual(table.grant("a", "w", now=6, ttl=5).token, second.token + 1)

    def test_rejects_invalid_arguments(self) -> None:
        cases = [
            {"resource": ""},
            {"resource": " a"},
            {"resource": 7},
            {"holder": ""},
            {"holder": None},
            {"now": -1},
            {"now": 1.5},
            {"now": True},
            {"ttl": 0},
            {"ttl": -3},
            {"ttl": "5"},
        ]
        for overrides in cases:
            kwargs = {"resource": "a", "holder": "w", "now": 0, "ttl": 1, **overrides}
            with self.subTest(overrides=overrides), self.assertRaises(LeaseError):
                LeaseTable().grant(**kwargs)


class TestRenewAndRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("queue-a", "worker-1", now=0, ttl=10)

    def test_renew_extends_and_keeps_token(self) -> None:
        renewed = self.table.renew("queue-a", "worker-1", self.lease.token, now=9, ttl=10)
        self.assertEqual(renewed, Lease(resource="queue-a", token=1, holder="worker-1", granted_at=0, expires_at=19))
        self.assertEqual(self.table.get("queue-a"), renewed)

    def test_renew_never_shortens(self) -> None:
        renewed = self.table.renew("queue-a", "worker-1", self.lease.token, now=1, ttl=1)
        self.assertEqual(renewed.expires_at, 10)

    def test_renew_at_expiry_boundary_fails(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("queue-a", "worker-1", self.lease.token, now=10, ttl=5)

    def test_wrong_holder_or_token_is_stale(self) -> None:
        for holder, token in (("worker-2", 1), ("worker-1", 2)):
            with self.subTest(holder=holder, token=token):
                with self.assertRaises(StaleTokenError):
                    self.table.renew("queue-a", holder, token, now=1, ttl=5)
                with self.assertRaises(StaleTokenError):
                    self.table.release("queue-a", holder, token, now=1)

    def test_unknown_resource_is_stale(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.release("queue-b", "worker-1", 1, now=0)

    def test_old_holder_fenced_after_regrant(self) -> None:
        self.table.grant("queue-a", "worker-1", now=10, ttl=10)
        with self.assertRaises(StaleTokenError):
            self.table.renew("queue-a", "worker-1", self.lease.token, now=11, ttl=5)

    def test_release_frees_resource(self) -> None:
        self.assertEqual(self.table.release("queue-a", "worker-1", 1, now=5), self.lease)
        self.assertIsNone(self.table.get("queue-a"))
        self.assertEqual(self.table.grant("queue-a", "worker-2", now=5, ttl=1).token, 2)

    def test_rejects_invalid_arguments(self) -> None:
        for token, now, ttl in ((0, 1, 1), (True, 1, 1), (1, -1, 1), (1, 1, 0)):
            with self.subTest(token=token, now=now, ttl=ttl), self.assertRaises(LeaseError):
                self.table.renew("queue-a", "worker-1", token, now=now, ttl=ttl)


class TestSweepAndQueries(unittest.TestCase):
    def test_empty_table(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.sweep(now=0), [])
        self.assertEqual(table.active(now=0), [])
        self.assertEqual(table.snapshot(), [])
        self.assertIsNone(table.get("a"))
        self.assertFalse(table.check_token("a", 1, now=0))

    def test_sweep_removes_expired_in_deterministic_order(self) -> None:
        table = LeaseTable()
        table.grant("c", "w", now=0, ttl=5)
        table.grant("b", "w", now=0, ttl=3)
        table.grant("a", "w", now=0, ttl=5)
        table.grant("d", "w", now=0, ttl=9)
        swept = table.sweep(now=5)
        self.assertEqual([lease.resource for lease in swept], ["b", "a", "c"])
        self.assertEqual([lease.resource for lease in table.active(now=5)], ["d"])
        self.assertEqual(table.sweep(now=5), [])

    def test_sweep_keeps_lease_just_before_expiry(self) -> None:
        table = LeaseTable()
        table.grant("a", "w", now=0, ttl=5)
        self.assertEqual(table.sweep(now=4), [])
        self.assertEqual(len(table.sweep(now=5)), 1)

    def test_active_excludes_expired_but_unswept(self) -> None:
        table = LeaseTable()
        table.grant("z", "w", now=0, ttl=10)
        table.grant("y", "w", now=0, ttl=2)
        self.assertEqual([lease.resource for lease in table.active(now=0)], ["y", "z"])
        self.assertEqual([lease.resource for lease in table.active(now=2)], ["z"])
        self.assertIsNotNone(table.get("y"))

    def test_check_token_fencing(self) -> None:
        table = LeaseTable()
        old = table.grant("a", "w1", now=0, ttl=5)
        self.assertTrue(table.check_token("a", old.token, now=4))
        self.assertFalse(table.check_token("a", old.token, now=5))
        new = table.grant("a", "w2", now=5, ttl=5)
        self.assertFalse(table.check_token("a", old.token, now=6))
        self.assertTrue(table.check_token("a", new.token, now=6))
        self.assertFalse(table.check_token("a", new.token + 1, now=6))

    def test_query_validation(self) -> None:
        table = LeaseTable()
        calls = [
            lambda: table.sweep(now=-1),
            lambda: table.active(now="0"),
            lambda: table.check_token("a", 0, now=0),
            lambda: table.check_token("", 1, now=0),
            lambda: table.check_token("a", 1, now=-1),
            lambda: table.get(None),
        ]
        for index, call in enumerate(calls):
            with self.subTest(index=index), self.assertRaises(LeaseError):
                call()

    def test_snapshot_sorted_and_json_ready(self) -> None:
        table = LeaseTable()
        table.grant("b", "w2", now=1, ttl=2)
        table.grant("a", "w1", now=0, ttl=4)
        snapshot = table.snapshot()
        self.assertEqual(
            snapshot,
            [
                {"resource": "a", "holder": "w1", "token": 1, "granted_at": 0, "expires_at": 4},
                {"resource": "b", "holder": "w2", "token": 1, "granted_at": 1, "expires_at": 3},
            ],
        )
        json.dumps(snapshot)


class TestLease(unittest.TestCase):
    def test_rejects_malformed_fields(self) -> None:
        cases = [
            {"token": 0},
            {"token": "3"},
            {"granted_at": -1},
            {"expires_at": 10},
            {"expires_at": 5},
            {"holder": "worker-1\n"},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(LeaseError):
                Lease(**record(**overrides))

    def test_is_active_boundary(self) -> None:
        lease = Lease(**record())
        self.assertTrue(lease.is_active(19))
        self.assertFalse(lease.is_active(20))
        with self.assertRaises(LeaseError):
            lease.is_active(-1)


class TestLoadLeases(unittest.TestCase):
    def test_round_trip_and_token_continuation(self) -> None:
        records = [record(resource="b", token=7), record()]
        table = load_leases(records)
        self.assertEqual(table.snapshot(), sorted(records, key=lambda item: item["resource"]))
        self.assertEqual(table.grant("queue-a", "worker-2", now=20, ttl=5).token, 4)
        self.assertEqual(load_leases(table.snapshot()).snapshot(), table.snapshot())

    def test_loaded_active_lease_still_conflicts(self) -> None:
        table = load_leases([record()])
        with self.assertRaises(LeaseConflictError):
            table.grant("queue-a", "worker-2", now=19, ttl=5)

    def test_empty_records(self) -> None:
        self.assertEqual(load_leases([]).snapshot(), [])
        self.assertEqual(load_leases(iter(())).snapshot(), [])

    def test_rejects_malformed_records(self) -> None:
        missing = record()
        del missing["holder"]
        cases = [
            None,
            "queue-a",
            record(),
            [None],
            [["resource", "queue-a"]],
            [missing],
            [{**record(), "extra": 1}],
            [record(token=-1)],
            [record(expires_at=None)],
            [record(), record(holder="worker-2")],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(LeaseError):
                load_leases(records)

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(LeaseError, r"^record 1: token"):
            load_leases([record(resource="a"), record(resource="b", token=0)])


if __name__ == "__main__":
    unittest.main()
