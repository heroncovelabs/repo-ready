import unittest

from repo_ready.d28c_lease_table_018 import Lease, LeaseError, LeaseTable


class TestLeaseTable(unittest.TestCase):
    def setUp(self) -> None:
        self.t = LeaseTable()

    def test_grant(self) -> None:
        self.assertEqual(self.t.grant("r", "w", 10, 5), Lease("r", "w", 1, 10, 15))

    def test_conflict_and_expiry_boundary(self) -> None:
        self.t.grant("r", "w", 0, 5)
        with self.assertRaises(LeaseError):
            self.t.grant("r", "x", 4, 5)
        self.assertEqual(self.t.grant("r", "x", 5, 5).token, 2)

    def test_renew(self) -> None:
        self.t.grant("r", "w", 0, 5)
        lease = self.t.renew("r", 1, 4, 10)
        self.assertEqual((lease.token, lease.granted_at, lease.expires_at), (1, 0, 14))

    def test_renew_expired_or_stale(self) -> None:
        self.t.grant("r", "w", 0, 5)
        with self.assertRaises(LeaseError):
            self.t.renew("r", 1, 5, 5)
        self.t.grant("r", "x", 5, 5)
        with self.assertRaises(LeaseError):
            self.t.renew("r", 1, 6, 5)
        with self.assertRaises(LeaseError):
            self.t.check("missing", 1, 0)

    def test_release(self) -> None:
        self.t.grant("r", "w", 0, 5)
        self.t.release("r", 1, 1)
        with self.assertRaises(LeaseError):
            self.t.check("r", 1, 1)
        self.assertEqual(self.t.grant("r", "w", 1, 5).token, 2)

    def test_sweep_sorted(self) -> None:
        self.t.grant("b", "w", 0, 1)
        self.t.grant("a", "w", 0, 1)
        self.t.grant("c", "w", 0, 10)
        self.assertEqual([l.resource for l in self.t.sweep(1)], ["a", "b"])
        self.assertEqual(self.t.sweep(1), ())
        self.assertEqual([l.resource for l in self.t.active(1)], ["c"])

    def test_empty(self) -> None:
        self.assertEqual(self.t.sweep(0), ())
        self.assertEqual(self.t.active(0), ())

    def test_validation(self) -> None:
        bad = [
            lambda: self.t.grant("", "w", 0, 1),
            lambda: self.t.grant(" r", "w", 0, 1),
            lambda: self.t.grant(1, "w", 0, 1),  # type: ignore[arg-type]
            lambda: self.t.grant("r", "", 0, 1),
            lambda: self.t.grant("r", "w", -1, 1),
            lambda: self.t.grant("r", "w", True, 1),  # type: ignore[arg-type]
            lambda: self.t.grant("r", "w", 0, 0),
            lambda: self.t.grant("r", "w", 0, 1.5),  # type: ignore[arg-type]
            lambda: self.t.check("r", 0, 0),
            lambda: self.t.sweep(-1),
            lambda: self.t.active("1"),  # type: ignore[arg-type]
        ]
        for call in bad:
            with self.assertRaises(LeaseError):
                call()


if __name__ == "__main__":
    unittest.main()
