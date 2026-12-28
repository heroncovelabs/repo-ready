import dataclasses
import unittest

from repo_ready.d28c_lease_table_078 import (
    RECORD_FIELDS,
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
)


def record(**overrides: object) -> dict:
    base = {"resource": "r", "holder": "w", "token": 1, "granted_at": 0, "expires_at": 10}
    base.update(overrides)
    return base


class TestGrant(unittest.TestCase):
    def test_grant_returns_lease(self) -> None:
        table = LeaseTable()
        lease = table.grant("jobs", "worker-1", now=5, ttl=10)
        self.assertEqual(lease, Lease("jobs", "worker-1", 1, 5, 15))
        self.assertEqual(table.active(5), (lease,))

    def test_conflict_while_active(self) -> None:
        table = LeaseTable()
        table.grant("jobs", "a", 0, 10)
        with self.assertRaises(LeaseConflictError) as ctx:
            table.grant("jobs", "b", 9, 10)
        self.assertIsInstance(ctx.exception, LeaseError)
        with self.assertRaises(LeaseConflictError):
            table.grant("jobs", "a", 9, 10)

    def test_expiry_boundary_allows_regrant_with_higher_token(self) -> None:
        table = LeaseTable()
        table.grant("jobs", "a", 0, 10)
        lease = table.grant("jobs", "b", 10, 1)
        self.assertEqual((lease.holder, lease.token), ("b", 2))

    def test_tokens_are_per_resource_and_survive_release(self) -> None:
        table = LeaseTable()
        first = table.grant("x", "a", 0, 5)
        self.assertEqual(table.grant("y", "a", 0, 5).token, 1)
        table.release("x", first.token, 1)
        self.assertEqual(table.grant("x", "b", 2, 5).token, 2)

    def test_minimum_ttl(self) -> None:
        lease = LeaseTable().grant("r", "w", 0, 1)
        self.assertTrue(lease.is_active(0))
        self.assertFalse(lease.is_active(1))

    def test_lease_is_frozen(self) -> None:
        lease = LeaseTable().grant("r", "w", 0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.token = 9  # type: ignore[misc]


class TestRenewReleaseFencing(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()
        self.lease = self.table.grant("jobs", "a", 0, 10)

    def test_renew_extends_expiry_and_keeps_token(self) -> None:
        renewed = self.table.renew("jobs", self.lease.token, 9, 20)
        self.assertEqual(renewed, Lease("jobs", "a", 1, 0, 29))
        self.assertEqual(self.table.check_token("jobs", 1, 28), renewed)

    def test_renew_after_expiry_is_stale(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("jobs", self.lease.token, 10, 5)

    def test_superseded_token_is_fenced(self) -> None:
        newer = self.table.grant("jobs", "b", 10, 10)
        with self.assertRaises(StaleTokenError):
            self.table.check_token("jobs", self.lease.token, 11)
        with self.assertRaises(StaleTokenError):
            self.table.release("jobs", self.lease.token, 11)
        self.assertEqual(self.table.check_token("jobs", newer.token, 11), newer)

    def test_unknown_resource_or_token_is_stale(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.check_token("other", 1, 0)
        with self.assertRaises(StaleTokenError):
            self.table.renew("jobs", 2, 0, 5)

    def test_release_removes_lease(self) -> None:
        self.assertEqual(self.table.release("jobs", 1, 3), self.lease)
        self.assertEqual(self.table.active(3), ())
        with self.assertRaises(StaleTokenError):
            self.table.release("jobs", 1, 3)


class TestSweepAndOrdering(unittest.TestCase):
    def test_empty_table(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.sweep(0), ())
        self.assertEqual(table.active(0), ())
        self.assertEqual(table.to_records(), [])

    def test_sweep_returns_expired_sorted(self) -> None:
        table = LeaseTable()
        for name, ttl in (("c", 3), ("a", 5), ("b", 3), ("d", 9)):
            table.grant(name, "w", 0, ttl)
        swept = table.sweep(5)
        self.assertEqual([lease.resource for lease in swept], ["a", "b", "c"])
        self.assertEqual([lease.resource for lease in table.active(5)], ["d"])
        self.assertEqual(table.sweep(5), ())

    def test_active_excludes_expired_unswept(self) -> None:
        table = LeaseTable()
        table.grant("b", "w", 0, 2)
        table.grant("a", "w", 0, 1)
        self.assertEqual([lease.resource for lease in table.active(0)], ["a", "b"])
        self.assertEqual([lease.resource for lease in table.active(1)], ["b"])
        self.assertEqual(len(table.to_records()), 2)

    def test_deterministic_records_round_trip(self) -> None:
        table = LeaseTable()
        table.grant("z", "w2", 0, 4)
        table.grant("m", "w1", 1, 4)
        records = table.to_records()
        self.assertEqual([r["resource"] for r in records], ["m", "z"])
        self.assertEqual(list(records[0]), list(RECORD_FIELDS))
        restored = LeaseTable.from_records(records, now=2)
        self.assertEqual(restored.to_records(), records)
        self.assertEqual(restored.grant("z", "w3", 4, 1).token, 2)


class TestValidation(unittest.TestCase):
    def test_invalid_names(self) -> None:
        table = LeaseTable()
        for bad in ("", "   ", " padded", None, 3):
            with self.subTest(bad=bad), self.assertRaises(LeaseError):
                table.grant(bad, "w", 0, 1)  # type: ignore[arg-type]
            with self.subTest(holder=bad), self.assertRaises(LeaseError):
                table.grant("r", bad, 0, 1)  # type: ignore[arg-type]

    def test_invalid_integers(self) -> None:
        table = LeaseTable()
        for bad_ttl in (0, -1, True, 1.5, "5"):
            with self.subTest(ttl=bad_ttl), self.assertRaises(LeaseError):
                table.grant("r", "w", 0, bad_ttl)  # type: ignore[arg-type]
        for bad_now in (-1, False, 2.0, None):
            with self.subTest(now=bad_now), self.assertRaises(LeaseError):
                table.grant("r", "w", bad_now, 1)  # type: ignore[arg-type]
        table.grant("r", "w", 0, 5)
        for bad_token in (0, -1, True, "1"):
            with self.subTest(token=bad_token), self.assertRaises(LeaseError) as ctx:
                table.check_token("r", bad_token, 0)  # type: ignore[arg-type]
            self.assertNotIsInstance(ctx.exception, StaleTokenError)

    def test_clock_cannot_go_backwards(self) -> None:
        table = LeaseTable()
        table.grant("r", "w", 10, 5)
        with self.assertRaises(LeaseError):
            table.sweep(9)
        self.assertEqual(len(table.active(10)), 1)

    def test_failed_grant_leaves_table_unchanged(self) -> None:
        table = LeaseTable()
        with self.assertRaises(LeaseError):
            table.grant("r", "w", 5, 0)
        self.assertEqual(table.grant("r", "w", 0, 1).token, 1)


class TestMalformedRecords(unittest.TestCase):
    def assert_rejected(self, records: list, message: str, now: int = 0) -> None:
        with self.assertRaises(LeaseError) as ctx:
            LeaseTable.from_records(records, now=now)
        self.assertIn(message, str(ctx.exception))

    def test_empty_records(self) -> None:
        self.assertEqual(LeaseTable.from_records([]).to_records(), [])

    def test_not_a_mapping(self) -> None:
        self.assert_rejected([record(), ["r"]], "record 1: must be a mapping")

    def test_missing_and_extra_fields(self) -> None:
        missing = record()
        del missing["holder"]
        self.assert_rejected([missing], "record 0: fields must be exactly")
        self.assert_rejected([record(extra=1)], "record 0: fields must be exactly")

    def test_bad_field_values(self) -> None:
        cases = [
            (record(resource=""), "resource must be a non-empty string"),
            (record(holder=7), "holder must be a non-empty string"),
            (record(token=0), "token must be >= 1"),
            (record(granted_at=-1), "granted_at must be >= 0"),
            (record(expires_at="10"), "expires_at must be an integer"),
            (record(granted_at=10, expires_at=10), "expires_at must be after granted_at"),
        ]
        for bad, message in cases:
            with self.subTest(message=message):
                self.assert_rejected([bad], f"record 0: {message}", now=10)

    def test_granted_in_future(self) -> None:
        self.assert_rejected([record(granted_at=3)], "granted_at must not be after now", now=2)

    def test_duplicate_resource(self) -> None:
        self.assert_rejected([record(), record(token=2)], "record 1: duplicate resource 'r'")


if __name__ == "__main__":
    unittest.main()
