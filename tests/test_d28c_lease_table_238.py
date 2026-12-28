import dataclasses
import unittest

from repo_ready.d28c_lease_table_238 import (
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleTokenError,
)


class TestLease(unittest.TestCase):
    def test_is_active_boundary(self) -> None:
        lease = Lease("db", "w1", 1, 10, 20)
        self.assertTrue(lease.is_active(19))
        self.assertFalse(lease.is_active(20))

    def test_frozen(self) -> None:
        lease = Lease("db", "w1", 1, 0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.token = 2  # type: ignore[misc]

    def test_invalid_fields(self) -> None:
        cases = [
            ("", "w1", 1, 0, 1),
            (" db", "w1", 1, 0, 1),
            ("db", "  ", 1, 0, 1),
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


class TestGrantRenewRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()

    def test_empty_table(self) -> None:
        self.assertEqual(self.table.active(0), ())
        self.assertEqual(self.table.sweep(0), ())
        self.assertEqual(self.table.to_records(), [])
        self.assertIsNone(self.table.get("db", 0))

    def test_grant_issues_increasing_tokens(self) -> None:
        a = self.table.grant("db", "w1", 0, 10)
        b = self.table.grant("cache", "w2", 0, 5)
        self.assertEqual(a, Lease("db", "w1", 1, 0, 10))
        self.assertEqual(b, Lease("cache", "w2", 2, 0, 5))
        self.assertEqual(self.table.get("db", 9), a)

    def test_grant_conflict_while_active(self) -> None:
        self.table.grant("db", "w1", 0, 10)
        for holder in ("w1", "w2"):
            with self.subTest(holder=holder), self.assertRaises(LeaseConflictError):
                self.table.grant("db", holder, 9, 10)

    def test_regrant_after_expiry_gets_new_token(self) -> None:
        old = self.table.grant("db", "w1", 0, 10)
        new = self.table.grant("db", "w2", 10, 10)
        self.assertEqual(new.token, old.token + 1)
        self.assertEqual(new.holder, "w2")

    def test_renew_keeps_token_and_extends(self) -> None:
        lease = self.table.grant("db", "w1", 0, 10)
        renewed = self.table.renew("db", lease.token, 9, 30)
        self.assertEqual(renewed, Lease("db", "w1", lease.token, 0, 39))
        self.assertEqual(self.table.get("db", 38), renewed)

    def test_renew_expired_is_stale(self) -> None:
        lease = self.table.grant("db", "w1", 0, 10)
        with self.assertRaises(StaleTokenError):
            self.table.renew("db", lease.token, 10, 5)

    def test_release(self) -> None:
        lease = self.table.grant("db", "w1", 0, 10)
        self.assertEqual(self.table.release("db", lease.token, 5), lease)
        self.assertIsNone(self.table.get("db", 5))
        with self.assertRaises(StaleTokenError):
            self.table.release("db", lease.token, 5)

    def test_invalid_arguments(self) -> None:
        lease = self.table.grant("db", "w1", 0, 10)
        calls = [
            lambda: self.table.grant("db2", "w1", 0, 0),
            lambda: self.table.grant("db2", "w1", -1, 5),
            lambda: self.table.grant("", "w1", 0, 5),
            lambda: self.table.grant("db2", "", 0, 5),
            lambda: self.table.renew("db", lease.token, 0, 0),
            lambda: self.table.renew("db", "1", 0, 5),
            lambda: self.table.check_fence("db", 0, 0),
            lambda: self.table.active(-1),
            lambda: self.table.sweep(1.0),
        ]
        for index, call in enumerate(calls):
            with self.subTest(index=index), self.assertRaises(LeaseError):
                call()  # type: ignore[no-untyped-call]


class TestFencing(unittest.TestCase):
    def test_old_token_rejected_after_regrant(self) -> None:
        table = LeaseTable()
        old = table.grant("db", "w1", 0, 10)
        new = table.grant("db", "w2", 15, 10)
        self.assertEqual(table.check_fence("db", new.token, 15), new)
        for call in (
            lambda: table.check_fence("db", old.token, 15),
            lambda: table.renew("db", old.token, 15, 10),
            lambda: table.release("db", old.token, 15),
        ):
            with self.assertRaises(StaleTokenError):
                call()
        self.assertEqual(table.get("db", 15), new)

    def test_unknown_resource_is_stale(self) -> None:
        with self.assertRaises(StaleTokenError):
            LeaseTable().check_fence("db", 1, 0)

    def test_stale_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(StaleTokenError, LeaseError))
        self.assertTrue(issubclass(LeaseConflictError, LeaseError))
        self.assertTrue(issubclass(LeaseError, ValueError))


class TestSweepAndOrdering(unittest.TestCase):
    def test_sweep_returns_expired_sorted(self) -> None:
        table = LeaseTable()
        table.grant("zeta", "w1", 0, 5)
        table.grant("alpha", "w2", 0, 5)
        table.grant("mid", "w3", 0, 3)
        keep = table.grant("keep", "w4", 0, 100)
        swept = table.sweep(5)
        self.assertEqual([lease.resource for lease in swept], ["mid", "alpha", "zeta"])
        self.assertEqual(table.active(5), (keep,))
        self.assertEqual([r["resource"] for r in table.to_records()], ["keep"])
        self.assertEqual(table.sweep(5), ())

    def test_active_sorted_by_resource(self) -> None:
        table = LeaseTable()
        for name in ("c", "a", "b"):
            table.grant(name, "w", 0, 10)
        self.assertEqual([lease.resource for lease in table.active(0)], ["a", "b", "c"])

    def test_deterministic_across_runs(self) -> None:
        def run() -> list[dict[str, object]]:
            table = LeaseTable()
            for index, name in enumerate(("q", "b", "x")):
                table.grant(name, f"w{index}", index, 10)
            table.renew("b", 2, 5, 20)
            return table.to_records()

        self.assertEqual(run(), run())


class TestRecords(unittest.TestCase):
    def record(self, **overrides: object) -> dict[str, object]:
        base: dict[str, object] = {
            "resource": "db",
            "holder": "w1",
            "token": 4,
            "granted_at": 0,
            "expires_at": 10,
        }
        base.update(overrides)
        return base

    def test_round_trip_and_token_continuation(self) -> None:
        records = [self.record(resource="z", token=7), self.record(resource="a", token=4)]
        table = LeaseTable.from_records(records)
        self.assertEqual([r["resource"] for r in table.to_records()], ["a", "z"])
        self.assertEqual(LeaseTable.from_records(table.to_records()).to_records(), table.to_records())
        self.assertEqual(table.grant("new", "w2", 0, 1).token, 8)

    def test_empty_records(self) -> None:
        self.assertEqual(LeaseTable.from_records([]).to_records(), [])
        self.assertEqual(LeaseTable.from_records([]).grant("db", "w", 0, 1).token, 1)

    def test_malformed_records(self) -> None:
        missing = self.record()
        del missing["holder"]
        cases = [
            ["not a mapping"],
            [missing],
            [self.record(extra=1)],
            [self.record(token="4")],
            [self.record(expires_at=0)],
            [self.record(), self.record(token=5)],
            [self.record(), self.record(resource="other")],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(LeaseError):
                LeaseTable.from_records(records)  # type: ignore[arg-type]

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(LeaseError, r"^record 1: token must be an integer$"):
            LeaseTable.from_records([self.record(), self.record(resource="b", token=None)])


if __name__ == "__main__":
    unittest.main()
