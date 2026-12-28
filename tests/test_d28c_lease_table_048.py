import dataclasses
import unittest

from repo_ready.d28c_lease_table_048 import (
    LeaseExpiredError,
    LeaseGrant,
    LeaseHeldError,
    LeaseTable,
    StaleTokenError,
)


class TestLeaseGrant(unittest.TestCase):
    def test_is_active_before_expiry_only(self) -> None:
        lease = LeaseGrant("r", "w", 1, 0, 10)
        self.assertTrue(lease.is_active(0))
        self.assertTrue(lease.is_active(9))
        self.assertFalse(lease.is_active(10))
        self.assertFalse(lease.is_active(11))

    def test_is_frozen(self) -> None:
        lease = LeaseGrant("r", "w", 1, 0, 10)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.worker = "other"  # type: ignore[misc]

    def test_rejects_expiry_not_after_issue(self) -> None:
        with self.assertRaises(ValueError):
            LeaseGrant("r", "w", 1, 5, 5)
        with self.assertRaises(ValueError):
            LeaseGrant("r", "w", 1, 5, 4)

    def test_rejects_bad_fields(self) -> None:
        with self.assertRaises(TypeError):
            LeaseGrant(None, "w", 1, 0, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LeaseGrant("  ", "w", 1, 0, 1)
        with self.assertRaises(TypeError):
            LeaseGrant("r", ["w"], 1, 0, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LeaseGrant("r", "w", 0, 0, 1)
        with self.assertRaises(TypeError):
            LeaseGrant("r", "w", True, 0, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LeaseGrant("r", "w", 1, -1, 1)
        with self.assertRaises(TypeError):
            LeaseGrant("r", "w", 1, 0, 1.0)  # type: ignore[arg-type]

    def test_orders_by_resource_then_worker(self) -> None:
        a = LeaseGrant("a", "w", 1, 0, 1)
        b = LeaseGrant("b", "w", 2, 0, 1)
        self.assertLess(a, b)


class TestLeaseTableConstruction(unittest.TestCase):
    def test_default_ttl(self) -> None:
        self.assertEqual(LeaseTable().ttl, 30)

    def test_rejects_bad_ttl(self) -> None:
        for bad in (0, -1):
            with self.subTest(ttl=bad), self.assertRaises(ValueError):
                LeaseTable(bad)
        for bad in (True, 2.0, "30", None):
            with self.subTest(ttl=bad), self.assertRaises(TypeError):
                LeaseTable(bad)  # type: ignore[arg-type]

    def test_empty_table(self) -> None:
        table = LeaseTable()
        self.assertEqual(len(table), 0)
        self.assertEqual(table.active(0), ())
        self.assertEqual(table.sweep(100), ())


class TestGrant(unittest.TestCase):
    def test_grant_sets_window_and_first_token(self) -> None:
        table = LeaseTable(ttl=5)
        lease = table.grant("db", "w1", 10)
        self.assertEqual(lease, LeaseGrant("db", "w1", 1, 10, 15))
        self.assertEqual(len(table), 1)

    def test_held_resource_rejects_second_grant(self) -> None:
        table = LeaseTable(ttl=5)
        table.grant("db", "w1", 0)
        with self.assertRaises(LeaseHeldError):
            table.grant("db", "w2", 4)

    def test_grant_at_exact_expiry_succeeds_and_tokens_increase(self) -> None:
        table = LeaseTable(ttl=5)
        first = table.grant("db", "w1", 0)
        second = table.grant("db", "w2", 5)
        self.assertGreater(second.token, first.token)
        self.assertEqual(second.worker, "w2")

    def test_tokens_never_repeat_across_resources(self) -> None:
        table = LeaseTable(ttl=5)
        tokens = [table.grant(f"r{i}", "w", 0).token for i in range(3)]
        self.assertEqual(tokens, [1, 2, 3])

    def test_grant_validates_arguments(self) -> None:
        table = LeaseTable()
        with self.assertRaises(TypeError):
            table.grant(None, "w", 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            table.grant("r", "", 0)
        with self.assertRaises(TypeError):
            table.grant("r", "w", "0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            table.grant("r", "w", -1)
        with self.assertRaises(TypeError):
            table.grant("r", "w", False)  # type: ignore[arg-type]
        self.assertEqual(len(table), 0)


class TestRenew(unittest.TestCase):
    def test_renew_extends_window_keeps_token(self) -> None:
        table = LeaseTable(ttl=10)
        lease = table.grant("r", "w", 0)
        renewed = table.renew("r", "w", lease.token, 6)
        self.assertEqual(renewed.token, lease.token)
        self.assertEqual(renewed.issued_at, 6)
        self.assertEqual(renewed.expires_at, 16)
        self.assertTrue(table.check("r", lease.token, 15))

    def test_renew_wrong_worker_is_stale(self) -> None:
        table = LeaseTable(ttl=10)
        lease = table.grant("r", "w", 0)
        with self.assertRaises(StaleTokenError):
            table.renew("r", "intruder", lease.token, 1)

    def test_renew_old_token_after_regrant_is_stale(self) -> None:
        table = LeaseTable(ttl=5)
        old = table.grant("r", "w1", 0)
        new = table.grant("r", "w2", 5)
        with self.assertRaises(StaleTokenError):
            table.renew("r", "w1", old.token, 6)
        self.assertEqual(table.renew("r", "w2", new.token, 6).token, new.token)

    def test_renew_after_expiry_raises_expired(self) -> None:
        table = LeaseTable(ttl=5)
        lease = table.grant("r", "w", 0)
        with self.assertRaises(LeaseExpiredError):
            table.renew("r", "w", lease.token, 5)

    def test_renew_unknown_resource_is_stale(self) -> None:
        with self.assertRaises(StaleTokenError):
            LeaseTable().renew("r", "w", 1, 0)

    def test_renew_validates_arguments(self) -> None:
        table = LeaseTable()
        table.grant("r", "w", 0)
        with self.assertRaises(TypeError):
            table.renew("r", "w", "1", 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            table.renew("r", "w", 0, 0)
        with self.assertRaises(ValueError):
            table.renew("r", "w", 1, -3)
        with self.assertRaises(TypeError):
            table.renew("r", ["w"], 1, 0)  # type: ignore[arg-type]


class TestRelease(unittest.TestCase):
    def test_release_frees_resource(self) -> None:
        table = LeaseTable(ttl=5)
        lease = table.grant("r", "w1", 0)
        self.assertEqual(table.release("r", "w1", lease.token, 1), lease)
        self.assertEqual(len(table), 0)
        table.grant("r", "w2", 1)

    def test_release_with_stale_token_rejected_and_keeps_lease(self) -> None:
        table = LeaseTable(ttl=5)
        table.grant("r", "w", 0)
        with self.assertRaises(StaleTokenError):
            table.release("r", "w", 99, 1)
        self.assertEqual(len(table), 1)

    def test_release_after_expiry_raises_expired(self) -> None:
        table = LeaseTable(ttl=5)
        lease = table.grant("r", "w", 0)
        with self.assertRaises(LeaseExpiredError):
            table.release("r", "w", lease.token, 9)


class TestCheckFencing(unittest.TestCase):
    def test_check_returns_current_lease(self) -> None:
        table = LeaseTable(ttl=5)
        lease = table.grant("r", "w", 0)
        self.assertEqual(table.check("r", lease.token, 4), lease)

    def test_check_stale_token_after_new_grant(self) -> None:
        table = LeaseTable(ttl=5)
        old = table.grant("r", "w1", 0)
        table.grant("r", "w2", 5)
        with self.assertRaises(StaleTokenError):
            table.check("r", old.token, 5)

    def test_check_expired_current_lease(self) -> None:
        table = LeaseTable(ttl=5)
        lease = table.grant("r", "w", 0)
        with self.assertRaises(LeaseExpiredError):
            table.check("r", lease.token, 5)

    def test_check_validates_arguments(self) -> None:
        table = LeaseTable()
        with self.assertRaises(TypeError):
            table.check("r", 1.0, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            table.check("r", 0, 0)
        with self.assertRaises(TypeError):
            table.check(b"r", 1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            table.check("r", 1, -1)


class TestSweepAndActive(unittest.TestCase):
    def test_sweep_removes_only_expired_and_orders_output(self) -> None:
        table = LeaseTable(ttl=10)
        table.grant("c", "w", 0)   # expires 10
        table.grant("a", "w", 0)   # expires 10
        table.grant("b", "w", 5)   # expires 15
        table.grant("d", "w", 20)  # expires 30
        removed = table.sweep(12)
        self.assertEqual([x.resource for x in removed], ["a", "c"])
        self.assertEqual(len(table), 2)
        self.assertEqual(table.sweep(12), ())

    def test_sweep_orders_by_expiry_before_resource(self) -> None:
        table = LeaseTable(ttl=10)
        table.grant("z", "w", 0)   # expires 10
        table.grant("a", "w", 2)   # expires 12
        removed = table.sweep(20)
        self.assertEqual([x.resource for x in removed], ["z", "a"])

    def test_sweep_boundary_is_inclusive_of_expiry(self) -> None:
        table = LeaseTable(ttl=10)
        table.grant("r", "w", 0)
        self.assertEqual(table.sweep(9), ())
        self.assertEqual(len(table.sweep(10)), 1)

    def test_grant_after_sweep_gets_new_token(self) -> None:
        table = LeaseTable(ttl=1)
        first = table.grant("r", "w", 0)
        table.sweep(1)
        second = table.grant("r", "w", 1)
        self.assertGreater(second.token, first.token)

    def test_active_sorted_and_filters_expired(self) -> None:
        table = LeaseTable(ttl=10)
        table.grant("b", "w", 0)   # expires 10
        table.grant("a", "w", 5)   # expires 15
        self.assertEqual([x.resource for x in table.active(9)], ["a", "b"])
        self.assertEqual([x.resource for x in table.active(10)], ["a"])
        self.assertEqual(table.active(15), ())

    def test_active_and_sweep_validate_now(self) -> None:
        table = LeaseTable()
        with self.assertRaises(TypeError):
            table.active(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            table.active(-1)
        with self.assertRaises(TypeError):
            table.sweep(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            table.sweep(-1)


class TestDeterminism(unittest.TestCase):
    def test_same_script_gives_same_results(self) -> None:
        def run() -> list:
            t = LeaseTable(ttl=3)
            out = [t.grant("a", "w1", 0), t.grant("b", "w2", 1)]
            out.append(t.renew("a", "w1", 1, 2))
            out.extend(t.sweep(10))
            return out

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
