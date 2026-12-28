import unittest

from repo_ready.d28c_lease_table_008 import (
    MAX_TTL,
    Lease,
    LeaseError,
    LeaseHeldError,
    LeaseTable,
    StaleTokenError,
)


class TestGrant(unittest.TestCase):
    def test_grant_returns_exact_lease(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", now=10, ttl=5)
        self.assertEqual(
            lease,
            Lease(resource="db", worker="w1", token=1, granted_at=10, expires_at=15),
        )
        self.assertEqual(len(table), 1)
        self.assertIn("db", table)

    def test_tokens_strictly_increase(self) -> None:
        table = LeaseTable()
        a = table.grant("a", "w", now=0, ttl=1)
        b = table.grant("b", "w", now=0, ttl=1)
        self.assertEqual((a.token, b.token), (1, 2))

    def test_strips_names(self) -> None:
        table = LeaseTable()
        lease = table.grant("  db ", " w1 ", now=0, ttl=1)
        self.assertEqual((lease.resource, lease.worker), ("db", "w1"))
        self.assertIsNotNone(table.get("db", 0))

    def test_held_resource_rejected(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=0, ttl=10)
        with self.assertRaises(LeaseHeldError):
            table.grant("db", "w2", now=9, ttl=10)
        self.assertEqual(table.get("db", 9).worker, "w1")

    def test_expired_resource_is_regranted_with_new_token(self) -> None:
        table = LeaseTable()
        first = table.grant("db", "w1", now=0, ttl=10)
        second = table.grant("db", "w2", now=10, ttl=10)
        self.assertEqual(second.worker, "w2")
        self.assertEqual(second.token, first.token + 1)
        self.assertEqual(second.expires_at, 20)

    def test_boundary_ttl_and_now(self) -> None:
        table = LeaseTable()
        lease = table.grant("x", "w", now=0, ttl=1)
        self.assertEqual(lease.expires_at, 1)
        big = table.grant("y", "w", now=0, ttl=MAX_TTL)
        self.assertEqual(big.expires_at, MAX_TTL)

    def test_invalid_inputs(self) -> None:
        table = LeaseTable()
        cases = [
            (TypeError, dict(resource=1, worker="w", now=0, ttl=1)),
            (ValueError, dict(resource="", worker="w", now=0, ttl=1)),
            (ValueError, dict(resource="  ", worker="w", now=0, ttl=1)),
            (TypeError, dict(resource="r", worker=None, now=0, ttl=1)),
            (ValueError, dict(resource="r", worker="", now=0, ttl=1)),
            (TypeError, dict(resource="r", worker="w", now=1.5, ttl=1)),
            (TypeError, dict(resource="r", worker="w", now=True, ttl=1)),
            (ValueError, dict(resource="r", worker="w", now=-1, ttl=1)),
            (TypeError, dict(resource="r", worker="w", now=0, ttl="1")),
            (ValueError, dict(resource="r", worker="w", now=0, ttl=0)),
            (ValueError, dict(resource="r", worker="w", now=0, ttl=-3)),
            (ValueError, dict(resource="r", worker="w", now=0, ttl=MAX_TTL + 1)),
        ]
        for exc, kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(exc):
                table.grant(**kwargs)
        self.assertEqual(len(table), 0)


class TestRenew(unittest.TestCase):
    def test_renew_extends_from_now(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", now=0, ttl=10)
        renewed = table.renew("db", lease.token, now=5, ttl=10)
        self.assertEqual(
            renewed,
            Lease(resource="db", worker="w1", token=1, granted_at=0, expires_at=15),
        )
        self.assertEqual(table.get("db", 14), renewed)

    def test_renew_with_stale_token_rejected(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=0, ttl=10)
        table.sweep(now=10)
        table.grant("db", "w2", now=10, ttl=10)
        with self.assertRaises(StaleTokenError):
            table.renew("db", 1, now=11, ttl=10)
        self.assertEqual(table.get("db", 11).worker, "w2")

    def test_renew_unknown_resource_rejected(self) -> None:
        with self.assertRaises(StaleTokenError):
            LeaseTable().renew("nope", 1, now=0, ttl=1)

    def test_renew_after_expiry_rejected(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", now=0, ttl=10)
        with self.assertRaises(StaleTokenError):
            table.renew("db", lease.token, now=10, ttl=5)

    def test_renew_invalid_inputs(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", now=0, ttl=10)
        with self.assertRaises(TypeError):
            table.renew("db", "1", now=1, ttl=1)
        with self.assertRaises(ValueError):
            table.renew("db", lease.token, now=1, ttl=0)
        with self.assertRaises(ValueError):
            table.renew("", lease.token, now=1, ttl=1)
        with self.assertRaises(ValueError):
            table.renew("db", lease.token, now=-1, ttl=1)


class TestFailedOperationsLeaveStateIntact(unittest.TestCase):
    def test_rejected_renew_does_not_change_lease(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", now=0, ttl=10)
        with self.assertRaises(ValueError):
            table.renew("db", lease.token, now=1, ttl=0)
        self.assertEqual(table.get("db", 1), lease)

    def test_rejected_grant_does_not_consume_token(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=0, ttl=10)
        with self.assertRaises(LeaseHeldError):
            table.grant("db", "w2", now=1, ttl=10)
        other = table.grant("other", "w2", now=1, ttl=10)
        self.assertEqual(other.token, 2)

    def test_sweep_then_grant_on_same_resource(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=0, ttl=1)
        removed = table.sweep(now=1)
        self.assertEqual([l.worker for l in removed], ["w1"])
        fresh = table.grant("db", "w2", now=1, ttl=1)
        self.assertEqual((fresh.worker, fresh.token), ("w2", 2))


class TestRelease(unittest.TestCase):
    def test_release_frees_resource(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", now=0, ttl=10)
        self.assertEqual(table.release("db", lease.token, now=3), lease)
        self.assertEqual(len(table), 0)
        self.assertIsNone(table.get("db", 3))
        again = table.grant("db", "w2", now=3, ttl=1)
        self.assertEqual(again.token, 2)

    def test_release_stale_token_rejected(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", now=0, ttl=10)
        with self.assertRaises(StaleTokenError):
            table.release("db", 99, now=1)
        self.assertEqual(len(table), 1)

    def test_release_expired_rejected(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", now=0, ttl=10)
        with self.assertRaises(StaleTokenError):
            table.release("db", lease.token, now=10)
        self.assertEqual(len(table), 1)

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(LeaseHeldError, LeaseError))
        self.assertTrue(issubclass(StaleTokenError, LeaseError))


class TestSweep(unittest.TestCase):
    def test_sweep_removes_only_expired_in_order(self) -> None:
        table = LeaseTable()
        table.grant("c", "w", now=0, ttl=5)   # expires 5
        table.grant("a", "w", now=0, ttl=5)   # expires 5
        table.grant("b", "w", now=0, ttl=3)   # expires 3
        table.grant("d", "w", now=0, ttl=50)  # expires 50
        removed = table.sweep(now=5)
        self.assertEqual([(l.resource, l.expires_at) for l in removed], [("b", 3), ("a", 5), ("c", 5)])
        self.assertEqual([l.resource for l in table], ["d"])

    def test_sweep_boundary_is_inclusive(self) -> None:
        table = LeaseTable()
        table.grant("x", "w", now=0, ttl=4)
        self.assertEqual(table.sweep(now=3), [])
        self.assertEqual(len(table.sweep(now=4)), 1)

    def test_sweep_empty_table(self) -> None:
        self.assertEqual(LeaseTable().sweep(now=0), [])

    def test_sweep_invalid_now(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().sweep(now=-1)
        with self.assertRaises(TypeError):
            LeaseTable().sweep(now=2.0)

    def test_iteration_is_sorted_by_resource(self) -> None:
        table = LeaseTable()
        table.grant("zeta", "w", now=0, ttl=9)
        table.grant("alpha", "w", now=0, ttl=9)
        self.assertEqual([l.resource for l in table], ["alpha", "zeta"])


class TestGet(unittest.TestCase):
    def test_get_missing_and_expired(self) -> None:
        table = LeaseTable()
        self.assertIsNone(table.get("db", 0))
        table.grant("db", "w", now=0, ttl=2)
        self.assertIsNotNone(table.get("db", 1))
        self.assertIsNone(table.get("db", 2))
        self.assertNotIn(1.0, table)
        self.assertNotIn(None, table)


if __name__ == "__main__":
    unittest.main()
