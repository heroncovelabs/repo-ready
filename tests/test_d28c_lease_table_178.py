import dataclasses
import unittest

from repo_ready.d28c_lease_table_178 import (
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
    parse_lease_record,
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
    def test_grant_issues_increasing_tokens(self) -> None:
        table = LeaseTable()
        first = table.grant("b", "w1", now=0, ttl=5)
        second = table.grant("a", "w2", now=0, ttl=5)
        self.assertEqual(first, Lease("b", "w1", 1, 0, 5))
        self.assertEqual(second.token, 2)
        self.assertEqual(table.last_token, 2)

    def test_conflict_while_active(self) -> None:
        table = LeaseTable()
        table.grant("r", "w1", now=0, ttl=5)
        with self.assertRaises(LeaseConflictError):
            table.grant("r", "w2", now=4, ttl=5)
        with self.assertRaises(LeaseConflictError):
            table.grant("r", "w1", now=4, ttl=5)

    def test_expiry_boundary_allows_regrant_with_newer_token(self) -> None:
        table = LeaseTable()
        old = table.grant("r", "w1", now=0, ttl=5)
        self.assertIsNotNone(table.get("r", 4))
        self.assertIsNone(table.get("r", 5))
        new = table.grant("r", "w2", now=5, ttl=1)
        self.assertGreater(new.token, old.token)
        self.assertEqual(table.get("r", 5), new)

    def test_lease_is_frozen(self) -> None:
        lease = LeaseTable().grant("r", "w", now=0, ttl=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.token = 9  # type: ignore[misc]

    def test_invalid_grant_inputs(self) -> None:
        table = LeaseTable()
        bad_calls = [
            ("", "w", 0, 1),
            (" r", "w", 0, 1),
            ("r", "", 0, 1),
            ("r", None, 0, 1),
            ("r", "w", -1, 1),
            ("r", "w", 0, 0),
            ("r", "w", 0, True),
            ("r", "w", 1.5, 1),
            (7, "w", 0, 1),
        ]
        for args in bad_calls:
            with self.subTest(args=args), self.assertRaises(LeaseError):
                table.grant(*args)  # type: ignore[arg-type]
        self.assertEqual(table.active(0), ())
        self.assertEqual(table.last_token, 0)


class TestRenewAndRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("r", "w1", now=0, ttl=5)

    def test_renew_extends_and_keeps_token(self) -> None:
        renewed = self.table.renew("r", "w1", self.lease.token, now=4, ttl=10)
        self.assertEqual(renewed, Lease("r", "w1", 1, 0, 14))
        self.assertEqual(self.table.get("r", 13), renewed)

    def test_renew_after_expiry_is_stale(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("r", "w1", self.lease.token, now=5, ttl=5)

    def test_renew_wrong_holder_or_token(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("r", "w2", self.lease.token, now=1, ttl=5)
        with self.assertRaises(StaleTokenError):
            self.table.renew("r", "w1", self.lease.token + 1, now=1, ttl=5)
        with self.assertRaises(LeaseError):
            self.table.renew("r", "w1", self.lease.token, now=1, ttl=0)

    def test_release_frees_resource(self) -> None:
        self.assertEqual(self.table.release("r", "w1", self.lease.token, now=1), self.lease)
        self.assertIsNone(self.table.get("r", 1))
        self.assertEqual(self.table.grant("r", "w2", now=1, ttl=1).token, 2)

    def test_release_by_stale_holder_rejected(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.release("r", "w2", self.lease.token, now=1)
        with self.assertRaises(StaleTokenError):
            self.table.release("missing", "w1", self.lease.token, now=1)


class TestFencing(unittest.TestCase):
    def test_current_token_accepted(self) -> None:
        table = LeaseTable()
        lease = table.grant("r", "w1", now=0, ttl=5)
        self.assertEqual(table.check_fence("r", lease.token, now=4), lease)

    def test_old_token_rejected_after_takeover(self) -> None:
        table = LeaseTable()
        old = table.grant("r", "w1", now=0, ttl=5)
        new = table.grant("r", "w2", now=7, ttl=5)
        with self.assertRaises(StaleTokenError) as ctx:
            table.check_fence("r", old.token, now=8)
        self.assertIn("stale", str(ctx.exception))
        self.assertEqual(table.check_fence("r", new.token, now=8), new)

    def test_no_active_lease(self) -> None:
        table = LeaseTable()
        with self.assertRaises(StaleTokenError):
            table.check_fence("r", 1, now=0)

    def test_invalid_token(self) -> None:
        table = LeaseTable()
        table.grant("r", "w1", now=0, ttl=5)
        for token in (0, -1, True, "1", None):
            with self.subTest(token=token), self.assertRaises(LeaseError):
                table.check_fence("r", token, now=0)  # type: ignore[arg-type]


class TestSweepAndActive(unittest.TestCase):
    def test_empty_table(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.sweep(0), ())
        self.assertEqual(table.active(0), ())

    def test_sweep_removes_expired_in_resource_order(self) -> None:
        table = LeaseTable()
        table.grant("c", "w", now=0, ttl=3)
        table.grant("a", "w", now=0, ttl=3)
        table.grant("b", "w", now=0, ttl=10)
        expired = table.sweep(3)
        self.assertEqual([lease.resource for lease in expired], ["a", "c"])
        self.assertEqual([lease.resource for lease in table.active(3)], ["b"])
        self.assertEqual(table.sweep(3), ())

    def test_active_is_sorted_and_deterministic(self) -> None:
        table = LeaseTable()
        for name in ("z", "m", "a"):
            table.grant(name, "w", now=0, ttl=2)
        self.assertEqual([lease.resource for lease in table.active(1)], ["a", "m", "z"])
        self.assertEqual(table.active(1), table.active(1))
        self.assertEqual(table.active(2), ())

    def test_invalid_now(self) -> None:
        table = LeaseTable()
        for now in (-1, 1.0, None, False):
            with self.subTest(now=now):
                with self.assertRaises(LeaseError):
                    table.sweep(now)  # type: ignore[arg-type]
                with self.assertRaises(LeaseError):
                    table.active(now)  # type: ignore[arg-type]


class TestRecords(unittest.TestCase):
    def test_parse_valid_record(self) -> None:
        self.assertEqual(parse_lease_record(record()), Lease("queue-a", "worker-1", 3, 10, 20))

    def test_minimal_duration_boundary(self) -> None:
        self.assertEqual(parse_lease_record(record(granted_at=0, expires_at=1)).expires_at, 1)

    def test_malformed_records(self) -> None:
        missing = record()
        del missing["holder"]
        cases = [
            missing,
            record(extra=1),
            record(resource=""),
            record(holder=5),
            record(token=0),
            record(token="3"),
            record(granted_at=-1),
            record(expires_at=10),
            record(expires_at=True),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(LeaseError):
                parse_lease_record(case)
        with self.assertRaises(LeaseError):
            parse_lease_record(["resource"])  # type: ignore[arg-type]

    def test_from_records_restores_token_counter(self) -> None:
        table = LeaseTable.from_records(
            [record(resource="b", token=7), record(resource="a", token=4)]
        )
        self.assertEqual(table.last_token, 7)
        self.assertEqual([lease.resource for lease in table.active(15)], ["a", "b"])
        self.assertEqual(table.grant("c", "w", now=15, ttl=1).token, 8)

    def test_from_empty_records(self) -> None:
        table = LeaseTable.from_records([])
        self.assertEqual(table.last_token, 0)
        self.assertEqual(table.active(0), ())

    def test_from_records_rejects_duplicates(self) -> None:
        with self.assertRaises(LeaseError):
            LeaseTable.from_records([record(token=1), record(token=2)])


if __name__ == "__main__":
    unittest.main()
