import json
import unittest

from repo_ready.d28c_lease_table_228 import (
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
)


def record(**overrides):
    base = {"resource": "jobs/a", "holder": "w1", "token": 1, "granted_at": 0, "expires_at": 10}
    base.update(overrides)
    return base


class TestLease(unittest.TestCase):
    def test_round_trips_through_record(self) -> None:
        lease = Lease("jobs/a", "w1", 3, 5, 15)
        self.assertEqual(lease.to_record(), record(token=3, granted_at=5, expires_at=15))
        self.assertEqual(Lease.from_record(lease.to_record()), lease)
        json.dumps(lease.to_record())

    def test_expiry_boundary_is_exclusive(self) -> None:
        lease = Lease("jobs/a", "w1", 1, 0, 10)
        self.assertTrue(lease.is_live(9))
        self.assertFalse(lease.is_live(10))

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"resource": ""},
            {"resource": "  "},
            {"resource": " a"},
            {"holder": 7},
            {"token": 0},
            {"token": True},
            {"token": 1.0},
            {"granted_at": -1},
            {"expires_at": 0},
            {"granted_at": 10, "expires_at": 10},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(LeaseError):
                Lease(**record(**overrides))

    def test_rejects_malformed_records(self) -> None:
        missing = record()
        del missing["token"]
        for bad in (None, ["jobs/a"], missing, record(extra=1), record(token="1")):
            with self.subTest(record=bad), self.assertRaises(LeaseError):
                Lease.from_record(bad)


class TestGrant(unittest.TestCase):
    def test_grant_issues_lease(self) -> None:
        table = LeaseTable()
        lease = table.grant("jobs/a", "w1", now=0, ttl=10)
        self.assertEqual(lease, Lease("jobs/a", "w1", 1, 0, 10))
        self.assertEqual(table.leases(), (lease,))

    def test_conflict_while_live(self) -> None:
        table = LeaseTable()
        table.grant("jobs/a", "w1", now=0, ttl=10)
        for holder in ("w1", "w2"):
            with self.subTest(holder=holder), self.assertRaises(LeaseConflictError):
                table.grant("jobs/a", holder, now=9, ttl=5)

    def test_regrant_after_expiry_bumps_token(self) -> None:
        table = LeaseTable()
        table.grant("jobs/a", "w1", now=0, ttl=10)
        lease = table.grant("jobs/a", "w2", now=10, ttl=1)
        self.assertEqual((lease.holder, lease.token, lease.expires_at), ("w2", 2, 11))

    def test_tokens_are_per_resource(self) -> None:
        table = LeaseTable()
        a = table.grant("jobs/a", "w1", now=0, ttl=1)
        b = table.grant("jobs/b", "w1", now=0, ttl=1)
        self.assertEqual((a.token, b.token), (1, 1))

    def test_rejects_invalid_arguments(self) -> None:
        cases = [
            {"resource": "", "holder": "w1", "now": 0, "ttl": 1},
            {"resource": "a", "holder": None, "now": 0, "ttl": 1},
            {"resource": "a", "holder": "w1", "now": -1, "ttl": 1},
            {"resource": "a", "holder": "w1", "now": "0", "ttl": 1},
            {"resource": "a", "holder": "w1", "now": 0, "ttl": 0},
            {"resource": "a", "holder": "w1", "now": 0, "ttl": False},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(LeaseError):
                LeaseTable().grant(**kwargs)

    def test_rejects_time_going_backwards(self) -> None:
        table = LeaseTable()
        table.grant("jobs/a", "w1", now=5, ttl=1)
        with self.assertRaises(LeaseError):
            table.grant("jobs/b", "w1", now=4, ttl=1)
        self.assertEqual([lease.resource for lease in table.leases()], ["jobs/a"])


class TestRenewAndRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("jobs/a", "w1", now=0, ttl=10)

    def test_renew_extends_and_keeps_token(self) -> None:
        renewed = self.table.renew("jobs/a", "w1", 1, now=9, ttl=10)
        self.assertEqual(renewed, Lease("jobs/a", "w1", 1, 9, 19))
        self.assertEqual(self.table.leases(), (renewed,))

    def test_renew_rejects_wrong_holder_token_or_expired(self) -> None:
        cases = [("w2", 1, 5), ("w1", 2, 5), ("w1", 1, 10)]
        for holder, token, now in cases:
            with self.subTest(holder=holder, token=token, now=now), self.assertRaises(StaleTokenError):
                self.table.renew("jobs/a", holder, token, now=now, ttl=5)

    def test_renew_unknown_resource(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("jobs/zzz", "w1", 1, now=0, ttl=5)

    def test_renew_rejects_bad_ttl(self) -> None:
        with self.assertRaises(LeaseError):
            self.table.renew("jobs/a", "w1", 1, now=1, ttl=-5)

    def test_release_frees_resource(self) -> None:
        self.assertEqual(self.table.release("jobs/a", "w1", 1, now=3), self.lease)
        self.assertEqual(self.table.leases(), ())
        self.assertEqual(self.table.grant("jobs/a", "w2", now=3, ttl=1).token, 2)

    def test_release_rejects_stale_holder(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.release("jobs/a", "w2", 1, now=1)
        self.assertEqual(self.table.leases(), (self.lease,))


class TestFence(unittest.TestCase):
    def test_current_token_passes(self) -> None:
        table = LeaseTable()
        lease = table.grant("jobs/a", "w1", now=0, ttl=10)
        self.assertEqual(table.fence("jobs/a", 1, now=9), lease)

    def test_stale_token_after_takeover(self) -> None:
        table = LeaseTable()
        table.grant("jobs/a", "w1", now=0, ttl=10)
        table.grant("jobs/a", "w2", now=12, ttl=10)
        with self.assertRaises(StaleTokenError):
            table.fence("jobs/a", 1, now=13)
        self.assertEqual(table.fence("jobs/a", 2, now=13).holder, "w2")

    def test_expired_or_unknown_is_stale(self) -> None:
        table = LeaseTable()
        table.grant("jobs/a", "w1", now=0, ttl=10)
        for resource in ("jobs/a", "jobs/b"):
            with self.subTest(resource=resource), self.assertRaises(StaleTokenError):
                table.fence(resource, 1, now=10)

    def test_rejects_bad_token(self) -> None:
        for token in (0, -1, "1", None):
            with self.subTest(token=token), self.assertRaises(LeaseError):
                LeaseTable().fence("jobs/a", token, now=0)


class TestSweep(unittest.TestCase):
    def test_empty_table(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.sweep(now=0), ())
        self.assertEqual(table.leases(), ())
        self.assertEqual(table.to_records(), [])

    def test_removes_expired_in_sorted_order(self) -> None:
        table = LeaseTable()
        table.grant("jobs/c", "w3", now=0, ttl=5)
        table.grant("jobs/a", "w1", now=0, ttl=5)
        keep = table.grant("jobs/b", "w2", now=0, ttl=6)
        swept = table.sweep(now=5)
        self.assertEqual([lease.resource for lease in swept], ["jobs/a", "jobs/c"])
        self.assertEqual(table.leases(), (keep,))
        self.assertEqual(table.sweep(now=5), ())

    def test_sweep_preserves_fencing_sequence(self) -> None:
        table = LeaseTable()
        table.grant("jobs/a", "w1", now=0, ttl=1)
        table.sweep(now=1)
        self.assertEqual(table.grant("jobs/a", "w2", now=1, ttl=1).token, 2)


class TestFromRecords(unittest.TestCase):
    def test_round_trip_is_sorted(self) -> None:
        records = [record(resource="jobs/b", token=4), record(resource="jobs/a", granted_at=3)]
        table = LeaseTable.from_records(records)
        self.assertEqual(table.to_records(), sorted(records, key=lambda r: r["resource"]))
        self.assertEqual(table.grant("jobs/b", "w9", now=10, ttl=1).token, 5)

    def test_clock_starts_at_latest_grant(self) -> None:
        table = LeaseTable.from_records([record(granted_at=7, expires_at=20)])
        with self.assertRaises(LeaseError):
            table.sweep(now=6)

    def test_empty_records(self) -> None:
        self.assertEqual(LeaseTable.from_records([]).leases(), ())

    def test_rejects_malformed_input(self) -> None:
        cases = [
            None,
            "jobs/a",
            record(),
            [record(), record(holder="w2")],
            [record(), "oops"],
            [record(expires_at=-1)],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(LeaseError):
                LeaseTable.from_records(records)


if __name__ == "__main__":
    unittest.main()
