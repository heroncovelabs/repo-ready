import dataclasses
import unittest

from repo_ready.d28c_lease_table_038 import MAX_TTL_S, Lease, LeaseError, LeaseTable


class TestLeaseTable(unittest.TestCase):
    def setUp(self) -> None:
        self.t = LeaseTable()

    def test_grant(self) -> None:
        self.assertEqual(self.t.grant("r", "w1", 10, 5), Lease("r", "w1", 1, 10, 15))

    def test_grant_refused_while_active(self) -> None:
        self.t.grant("r", "w1", 0, 5)
        with self.assertRaises(LeaseError):
            self.t.grant("r", "w2", 4.9, 5)

    def test_expiry_boundary_and_token_increase(self) -> None:
        self.t.grant("r", "w1", 0, 5)
        lease = self.t.grant("r", "w2", 5, 5)
        self.assertEqual(lease.token, 2)

    def test_token_not_reused_after_release_and_sweep(self) -> None:
        a = self.t.grant("r", "w", 0, 1)
        self.assertTrue(self.t.release("r", "w", a.token))
        b = self.t.grant("r", "w", 0, 1)
        self.t.sweep(10)
        c = self.t.grant("r", "w", 10, 1)
        self.assertEqual((a.token, b.token, c.token), (1, 2, 3))

    def test_renew(self) -> None:
        a = self.t.grant("r", "w", 0, 5)
        b = self.t.renew("r", "w", a.token, 3, 10)
        self.assertEqual((b.token, b.granted_at, b.expires_at), (1, 0, 13))

    def test_renew_failures(self) -> None:
        a = self.t.grant("r", "w", 0, 5)
        with self.assertRaises(LeaseError):
            self.t.renew("r", "other", a.token, 1, 5)
        with self.assertRaises(LeaseError):
            self.t.renew("r", "w", 99, 1, 5)
        with self.assertRaises(LeaseError):
            self.t.renew("r", "w", a.token, 5, 5)  # expired exactly at boundary
        with self.assertRaises(LeaseError):
            self.t.renew("missing", "w", 1, 1, 5)

    def test_fencing(self) -> None:
        a = self.t.grant("r", "w1", 0, 5)
        self.assertTrue(self.t.is_token_current("r", a.token, 4))
        self.assertFalse(self.t.is_token_current("r", a.token, 5))
        b = self.t.grant("r", "w2", 5, 5)
        self.assertFalse(self.t.is_token_current("r", a.token, 6))
        self.assertTrue(self.t.is_token_current("r", b.token, 6))
        self.assertFalse(self.t.is_token_current("none", 1, 0))

    def test_release_mismatch(self) -> None:
        a = self.t.grant("r", "w", 0, 5)
        self.assertFalse(self.t.release("r", "x", a.token))
        self.assertFalse(self.t.release("r", "w", a.token + 1))
        self.assertFalse(self.t.release("nope", "w", 1))
        self.assertIsNotNone(self.t.get("r", 1))

    def test_sweep_sorted_and_removes(self) -> None:
        self.t.grant("b", "w", 0, 1)
        self.t.grant("a", "w", 0, 2)
        self.t.grant("c", "w", 0, 100)
        swept = self.t.sweep(2)
        self.assertEqual([l.resource for l in swept], ["a", "b"])
        self.assertEqual(self.t.sweep(2), ())
        self.assertEqual([l.resource for l in self.t.active(2)], ["c"])

    def test_empty_table(self) -> None:
        self.assertEqual(self.t.sweep(0), ())
        self.assertEqual(self.t.active(0), ())
        self.assertIsNone(self.t.get("r", 0))

    def test_active_sorted_excludes_expired(self) -> None:
        self.t.grant("z", "w", 0, 10)
        self.t.grant("a", "w", 0, 10)
        self.t.grant("m", "w", 0, 1)
        self.assertEqual([l.resource for l in self.t.active(1)], ["a", "z"])

    def test_frozen(self) -> None:
        lease = self.t.grant("r", "w", 0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.token = 5  # type: ignore[misc]

    def test_ttl_limits(self) -> None:
        self.assertEqual(self.t.grant("r", "w", 0, MAX_TTL_S).expires_at, MAX_TTL_S)
        for bad in (0, -1, -0.004, MAX_TTL_S + 0.001, float("nan"), float("inf"), True, "5", None):
            with self.assertRaises(LeaseError, msg=repr(bad)):
                self.t.grant("q", "w", 0, bad)  # type: ignore[arg-type]

    def test_now_validation(self) -> None:
        for bad in (-0.004, float("nan"), float("inf"), False, "1", None):
            with self.assertRaises(LeaseError, msg=repr(bad)):
                self.t.sweep(bad)  # type: ignore[arg-type]
        self.assertEqual(self.t.sweep(0), ())

    def test_name_validation(self) -> None:
        for bad in ("", " r", "r ", None, 3):
            with self.assertRaises(LeaseError, msg=repr(bad)):
                self.t.grant(bad, "w", 0, 1)  # type: ignore[arg-type]
            with self.assertRaises(LeaseError, msg=repr(bad)):
                self.t.grant("r", bad, 0, 1)  # type: ignore[arg-type]
            with self.assertRaises(LeaseError, msg=repr(bad)):
                self.t.get(bad, 0)  # type: ignore[arg-type]

    def test_token_validation(self) -> None:
        for bad in (0, -1, True, 1.0, "1", None):
            with self.assertRaises(LeaseError, msg=repr(bad)):
                self.t.is_token_current("r", bad, 0)  # type: ignore[arg-type]
            with self.assertRaises(LeaseError, msg=repr(bad)):
                self.t.release("r", "w", bad)  # type: ignore[arg-type]
            with self.assertRaises(LeaseError, msg=repr(bad)):
                self.t.renew("r", "w", bad, 0, 1)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LeaseError, ValueError))


if __name__ == "__main__":
    unittest.main()
