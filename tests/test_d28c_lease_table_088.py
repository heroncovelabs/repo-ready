import unittest

from repo_ready.d28c_lease_table_088 import (
    MAX_TICK,
    MAX_TTL,
    Lease,
    LeaseError,
    LeaseTable,
)


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()


class TestGrant(_Base):
    def test_grant_returns_lease_with_first_token(self) -> None:
        lease = self.table.grant("db", "w1", 10, 5)
        self.assertEqual(lease, Lease("db", "w1", 1, 15))
        self.assertEqual(len(self.table), 1)

    def test_grant_while_held_is_rejected(self) -> None:
        self.table.grant("db", "w1", 0, 10)
        with self.assertRaises(LeaseError):
            self.table.grant("db", "w2", 9, 10)

    def test_grant_after_expiry_succeeds_with_higher_token(self) -> None:
        first = self.table.grant("db", "w1", 0, 10)
        second = self.table.grant("db", "w2", 10, 10)
        self.assertEqual(second.token, first.token + 1)
        self.assertEqual(second.worker, "w2")

    def test_tokens_are_per_resource(self) -> None:
        self.assertEqual(self.table.grant("a", "w", 0, 1).token, 1)
        self.assertEqual(self.table.grant("b", "w", 0, 1).token, 1)

    def test_boundary_ttl_one_and_max_ttl(self) -> None:
        self.assertEqual(self.table.grant("a", "w", 0, 1).expires_at, 1)
        self.assertEqual(self.table.grant("b", "w", 0, MAX_TTL).expires_at, MAX_TTL)

    def test_boundary_expiry_at_max_tick(self) -> None:
        lease = self.table.grant("a", "w", MAX_TICK - 1, 1)
        self.assertEqual(lease.expires_at, MAX_TICK)

    def test_expiry_overflow_is_rejected(self) -> None:
        with self.assertRaises(LeaseError):
            self.table.grant("a", "w", MAX_TICK, 1)
        self.assertEqual(len(self.table), 0)

    def test_invalid_resource_and_worker(self) -> None:
        for bad in (None, 1, b"db", ["db"], "", "   "):
            with self.subTest(value=bad), self.assertRaises(LeaseError):
                self.table.grant(bad, "w", 0, 1)
            with self.subTest(value=bad), self.assertRaises(LeaseError):
                self.table.grant("db", bad, 0, 1)

    def test_invalid_numbers(self) -> None:
        bad_ints = (True, False, 1.0, "1", None, [1], -1, MAX_TICK + 1, 10**30)
        for bad in bad_ints:
            with self.subTest(now=bad), self.assertRaises(LeaseError):
                self.table.grant("db", "w", bad, 1)
        for bad in (True, 0, -5, MAX_TTL + 1, 2.5, "3", None, 10**30):
            with self.subTest(ttl=bad), self.assertRaises(LeaseError):
                self.table.grant("db", "w", 0, bad)

    def test_unhashable_and_odd_types_raise_lease_error(self) -> None:
        with self.assertRaises(LeaseError):
            self.table.grant(["x"], "w", 0, 1)
        with self.assertRaises(LeaseError):
            self.table.grant("db", {"w": 1}, 0, 1)


class TestRenew(_Base):
    def test_renew_extends_expiry_from_now(self) -> None:
        self.table.grant("db", "w1", 0, 10)
        renewed = self.table.renew("db", "w1", 1, 8, 10)
        self.assertEqual(renewed, Lease("db", "w1", 1, 18))
        self.assertIsNotNone(self.table.get("db", 17))

    def test_renew_with_stale_token_rejected(self) -> None:
        self.table.grant("db", "w1", 0, 5)
        self.table.release("db", "w1", 1, 1)
        self.table.grant("db", "w2", 5, 5)
        with self.assertRaises(LeaseError):
            self.table.renew("db", "w1", 1, 6, 5)

    def test_renew_by_foreign_worker_rejected(self) -> None:
        self.table.grant("db", "w1", 0, 5)
        with self.assertRaises(LeaseError):
            self.table.renew("db", "w2", 1, 1, 5)
        self.assertEqual(self.table.get("db", 1).expires_at, 5)

    def test_renew_after_expiry_rejected(self) -> None:
        self.table.grant("db", "w1", 0, 5)
        with self.assertRaises(LeaseError):
            self.table.renew("db", "w1", 1, 5, 5)

    def test_renew_without_lease_rejected(self) -> None:
        with self.assertRaises(LeaseError):
            self.table.renew("db", "w1", 1, 0, 5)

    def test_renew_invalid_arguments(self) -> None:
        self.table.grant("db", "w1", 0, 5)
        with self.assertRaises(LeaseError):
            self.table.renew("db", "w1", 0, 1, 5)
        with self.assertRaises(LeaseError):
            self.table.renew("db", "w1", True, 1, 5)
        with self.assertRaises(LeaseError):
            self.table.renew("db", "w1", 1, 1, 0)

    def test_renew_expiry_overflow_is_rejected(self) -> None:
        self.table.grant("db", "w1", 0, 10)
        with self.assertRaises(LeaseError):
            self.table.renew("db", "w1", 1, 1, MAX_TICK)
        self.assertEqual(self.table.get("db", 1).expires_at, 10)


class TestRelease(_Base):
    def test_release_removes_matching_lease(self) -> None:
        self.table.grant("db", "w1", 0, 5)
        self.assertTrue(self.table.release("db", "w1", 1, 2))
        self.assertIsNone(self.table.get("db", 2))
        self.assertEqual(len(self.table), 0)

    def test_release_wrong_worker_or_token_is_noop(self) -> None:
        self.table.grant("db", "w1", 0, 5)
        self.assertFalse(self.table.release("db", "w2", 1, 1))
        self.assertFalse(self.table.release("db", "w1", 2, 1))
        self.assertIsNotNone(self.table.get("db", 1))

    def test_release_expired_or_missing_returns_false(self) -> None:
        self.assertFalse(self.table.release("db", "w1", 1, 0))
        self.table.grant("db", "w1", 0, 5)
        self.assertFalse(self.table.release("db", "w1", 1, 5))

    def test_release_validates_arguments(self) -> None:
        with self.assertRaises(LeaseError):
            self.table.release("db", "w1", "1", 0)
        with self.assertRaises(LeaseError):
            self.table.release("db", "w1", 1, -1)


class TestQueries(_Base):
    def test_get_empty_table(self) -> None:
        self.assertIsNone(self.table.get("db", 0))

    def test_get_boundary_is_expired_at_expires_at(self) -> None:
        self.table.grant("db", "w1", 0, 5)
        self.assertIsNotNone(self.table.get("db", 4))
        self.assertIsNone(self.table.get("db", 5))

    def test_active_sorted_by_resource_and_excludes_expired(self) -> None:
        self.table.grant("zeta", "w", 0, 100)
        self.table.grant("alpha", "w", 0, 100)
        self.table.grant("mid", "w", 0, 3)
        names = [lease.resource for lease in self.table.active(3)]
        self.assertEqual(names, ["alpha", "zeta"])

    def test_active_on_empty_table(self) -> None:
        self.assertEqual(self.table.active(0), [])

    def test_get_and_active_validate_arguments(self) -> None:
        with self.assertRaises(LeaseError):
            self.table.get("", 0)
        with self.assertRaises(LeaseError):
            self.table.get("db", None)
        with self.assertRaises(LeaseError):
            self.table.active(1.5)


class TestSweep(_Base):
    def test_sweep_removes_expired_in_deterministic_order(self) -> None:
        self.table.grant("b", "w", 0, 5)
        self.table.grant("a", "w", 0, 5)
        self.table.grant("c", "w", 0, 2)
        self.table.grant("live", "w", 0, 50)
        swept = self.table.sweep(5)
        self.assertEqual([(l.expires_at, l.resource) for l in swept], [(2, "c"), (5, "a"), (5, "b")])
        self.assertEqual(len(self.table), 1)
        self.assertIsNotNone(self.table.get("live", 5))

    def test_sweep_empty_and_nothing_expired(self) -> None:
        self.assertEqual(self.table.sweep(0), [])
        self.table.grant("db", "w", 0, 10)
        self.assertEqual(self.table.sweep(9), [])
        self.assertEqual(len(self.table), 1)

    def test_sweep_validates_now(self) -> None:
        for bad in (None, "1", -1, MAX_TICK + 1, False):
            with self.subTest(now=bad), self.assertRaises(LeaseError):
                self.table.sweep(bad)

    def test_grant_after_sweep_keeps_token_monotonic(self) -> None:
        self.table.grant("db", "w1", 0, 1)
        self.table.sweep(1)
        self.assertEqual(self.table.grant("db", "w2", 1, 1).token, 2)


class TestFencing(_Base):
    def test_fence_accepts_increasing_and_equal_tokens(self) -> None:
        self.assertTrue(self.table.accept_fence("db", 1))
        self.assertTrue(self.table.accept_fence("db", 1))
        self.assertTrue(self.table.accept_fence("db", 3))

    def test_fence_rejects_stale_token(self) -> None:
        self.assertTrue(self.table.accept_fence("db", 2))
        self.assertFalse(self.table.accept_fence("db", 1))
        self.assertTrue(self.table.accept_fence("db", 2))

    def test_fence_is_per_resource(self) -> None:
        self.assertTrue(self.table.accept_fence("a", 5))
        self.assertTrue(self.table.accept_fence("b", 1))

    def test_fence_validates_arguments(self) -> None:
        with self.assertRaises(LeaseError):
            self.table.accept_fence("db", 0)
        with self.assertRaises(LeaseError):
            self.table.accept_fence("db", False)
        with self.assertRaises(LeaseError):
            self.table.accept_fence(None, 1)
        with self.assertRaises(LeaseError):
            self.table.accept_fence("db", 2.0)


class TestLeaseRecord(unittest.TestCase):
    def test_lease_is_frozen(self) -> None:
        lease = Lease("db", "w", 1, 2)
        with self.assertRaises(AttributeError):
            lease.token = 9  # type: ignore[misc]

    def test_lease_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LeaseError, ValueError))


if __name__ == "__main__":
    unittest.main()
