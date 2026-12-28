import unittest

from repo_ready.d28c_lease_table_188 import (
    MAX_TIME,
    MAX_TTL,
    LeaseError,
    LeaseGrant,
    LeaseHeldError,
    LeaseTable,
    StaleTokenError,
)


class TestConstruction(unittest.TestCase):
    def test_ttl_is_exposed(self) -> None:
        self.assertEqual(LeaseTable(5).ttl, 5)

    def test_ttl_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable(0)

    def test_ttl_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable(-1)

    def test_ttl_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable(True)

    def test_ttl_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable(1.5)

    def test_ttl_huge_int_rejected_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable(2**40)

    def test_empty_table_has_no_leases(self) -> None:
        table = LeaseTable(3)
        self.assertEqual(len(table), 0)
        self.assertEqual(table.active(0), ())
        self.assertEqual(table.sweep(0), ())


class TestAcquire(unittest.TestCase):
    def test_acquire_returns_grant_with_expiry(self) -> None:
        table = LeaseTable(10)
        grant = table.acquire("db", "w1", 100)
        self.assertEqual(grant, LeaseGrant("db", "w1", 1, 100, 110))
        self.assertTrue(grant.is_expired(110))
        self.assertFalse(grant.is_expired(109))

    def test_grant_is_frozen(self) -> None:
        grant = LeaseTable(1).acquire("db", "w1", 0)
        with self.assertRaises(Exception):
            grant.token = 99  # type: ignore[misc]

    def test_second_acquire_while_held_raises(self) -> None:
        table = LeaseTable(10)
        table.acquire("db", "w1", 0)
        with self.assertRaises(LeaseHeldError):
            table.acquire("db", "w2", 5)

    def test_acquire_after_expiry_gets_new_token(self) -> None:
        table = LeaseTable(10)
        first = table.acquire("db", "w1", 0)
        second = table.acquire("db", "w2", 10)
        self.assertEqual(second.worker_id, "w2")
        self.assertGreater(second.token, first.token)

    def test_tokens_strictly_increase_across_resources(self) -> None:
        table = LeaseTable(10)
        tokens = [table.acquire(f"r{i}", "w", 0).token for i in range(4)]
        self.assertEqual(tokens, [1, 2, 3, 4])

    def test_different_resources_are_independent(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w1", 0)
        table.acquire("b", "w2", 0)
        self.assertEqual(len(table), 2)

    def test_resource_with_control_char_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable(1).acquire("a\nb", "w", 0)

    def test_resource_list_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable(1).acquire(["a"], "w", 0)

    def test_empty_resource_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable(1).acquire("", "w", 0)

    def test_whitespace_padded_resource_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable(1).acquire(" a", "w", 0)

    def test_overlong_resource_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable(1).acquire("x" * 257, "w", 0)

    def test_non_str_resource_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable(1).acquire(None, "w", 0)

    def test_non_str_worker_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable(1).acquire("a", 7, 0)

    def test_empty_worker_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable(1).acquire("a", "", 0)

    def test_bool_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable(1).acquire("a", "w", False)

    def test_negative_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable(1).acquire("a", "w", -1)

    def test_float_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable(1).acquire("a", "w", 1.0)

    def test_now_above_max_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable(1).acquire("a", "w", MAX_TIME + 1)

    def test_huge_now_rejected_without_overflow_error(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable(1).acquire("a", "w", 10**30)

    def test_expiry_past_max_time_rejected(self) -> None:
        table = LeaseTable(10)
        with self.assertRaises(ValueError):
            table.acquire("a", "w", MAX_TIME)
        self.assertEqual(len(table), 0)

    def test_failed_acquire_does_not_advance_clock(self) -> None:
        table = LeaseTable(10)
        with self.assertRaises(ValueError):
            table.acquire("a", "w", MAX_TIME)
        self.assertEqual(table.acquire("a", "w", 0).expires_at, 10)

    def test_clock_going_backwards_rejected(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w", 50)
        with self.assertRaises(ValueError):
            table.acquire("b", "w", 49)

    def test_same_instant_is_allowed(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w", 50)
        table.acquire("b", "w", 50)


class TestRenew(unittest.TestCase):
    def test_renew_extends_expiry_and_keeps_token(self) -> None:
        table = LeaseTable(10)
        grant = table.acquire("a", "w", 0)
        renewed = table.renew("a", "w", grant.token, 5)
        self.assertEqual(renewed.token, grant.token)
        self.assertEqual(renewed.granted_at, 0)
        self.assertEqual(renewed.expires_at, 15)

    def test_renew_with_wrong_worker_raises(self) -> None:
        table = LeaseTable(10)
        grant = table.acquire("a", "w", 0)
        with self.assertRaises(StaleTokenError):
            table.renew("a", "other", grant.token, 1)

    def test_renew_with_stale_token_raises(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w", 0)
        with self.assertRaises(StaleTokenError):
            table.renew("a", "w", 99, 1)

    def test_renew_after_expiry_raises(self) -> None:
        table = LeaseTable(10)
        grant = table.acquire("a", "w", 0)
        with self.assertRaises(StaleTokenError):
            table.renew("a", "w", grant.token, 10)

    def test_renew_missing_resource_raises(self) -> None:
        with self.assertRaises(StaleTokenError):
            LeaseTable(10).renew("a", "w", 1, 0)

    def test_renew_after_takeover_raises(self) -> None:
        table = LeaseTable(10)
        old = table.acquire("a", "w1", 0)
        table.acquire("a", "w2", 10)
        with self.assertRaises(StaleTokenError):
            table.renew("a", "w1", old.token, 11)

    def test_renew_token_zero_rejected(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w", 0)
        with self.assertRaises(ValueError):
            table.renew("a", "w", 0, 1)

    def test_renew_token_bool_rejected(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w", 0)
        with self.assertRaises(TypeError):
            table.renew("a", "w", True, 1)

    def test_renew_token_float_rejected(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w", 0)
        with self.assertRaises(TypeError):
            table.renew("a", "w", 1.0, 1)

    def test_renew_token_huge_rejected(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w", 0)
        with self.assertRaises(ValueError):
            table.renew("a", "w", 10**30, 1)

    def test_renew_expiry_overflow_rejected_and_state_kept(self) -> None:
        table = LeaseTable(MAX_TTL)
        grant = table.acquire("a", "w", MAX_TIME - MAX_TTL)
        self.assertEqual(grant.expires_at, MAX_TIME)
        with self.assertRaises(ValueError):
            table.renew("a", "w", grant.token, MAX_TIME - 2)
        self.assertTrue(table.check_token("a", grant.token, MAX_TIME - 2))


class TestRelease(unittest.TestCase):
    def test_release_returns_grant_and_frees_resource(self) -> None:
        table = LeaseTable(10)
        grant = table.acquire("a", "w1", 0)
        self.assertEqual(table.release("a", "w1", grant.token, 1), grant)
        self.assertEqual(len(table), 0)
        table.acquire("a", "w2", 1)

    def test_release_with_stale_token_raises(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w", 0)
        with self.assertRaises(StaleTokenError):
            table.release("a", "w", 42, 1)
        self.assertEqual(len(table), 1)

    def test_release_expired_raises(self) -> None:
        table = LeaseTable(10)
        grant = table.acquire("a", "w", 0)
        with self.assertRaises(StaleTokenError):
            table.release("a", "w", grant.token, 10)

    def test_release_bad_worker_type_rejected(self) -> None:
        table = LeaseTable(10)
        grant = table.acquire("a", "w", 0)
        with self.assertRaises(TypeError):
            table.release("a", ["w"], grant.token, 1)


class TestFencing(unittest.TestCase):
    def test_live_token_passes(self) -> None:
        table = LeaseTable(10)
        grant = table.acquire("a", "w", 0)
        self.assertTrue(table.check_token("a", grant.token, 9))

    def test_token_fails_at_expiry(self) -> None:
        table = LeaseTable(10)
        grant = table.acquire("a", "w", 0)
        self.assertFalse(table.check_token("a", grant.token, 10))

    def test_old_token_fails_after_takeover(self) -> None:
        table = LeaseTable(10)
        old = table.acquire("a", "w1", 0)
        new = table.acquire("a", "w2", 10)
        self.assertFalse(table.check_token("a", old.token, 10))
        self.assertTrue(table.check_token("a", new.token, 10))

    def test_unknown_resource_fails(self) -> None:
        self.assertFalse(LeaseTable(10).check_token("a", 1, 0))

    def test_check_token_validates_arguments(self) -> None:
        table = LeaseTable(10)
        with self.assertRaises(TypeError):
            table.check_token("a", "1", 0)
        with self.assertRaises(ValueError):
            table.check_token("a", 0, 0)
        with self.assertRaises(TypeError):
            table.check_token(None, 1, 0)

    def test_check_token_rejects_backwards_time(self) -> None:
        table = LeaseTable(10)
        table.check_token("a", 1, 5)
        with self.assertRaises(ValueError):
            table.check_token("a", 1, 4)

    def test_errors_share_base_class(self) -> None:
        self.assertTrue(issubclass(LeaseHeldError, LeaseError))
        self.assertTrue(issubclass(StaleTokenError, LeaseError))


class TestSweepAndActive(unittest.TestCase):
    def test_sweep_removes_expired_and_orders_by_resource(self) -> None:
        table = LeaseTable(10)
        table.acquire("zeta", "w", 0)
        table.acquire("alpha", "w", 0)
        table.acquire("mid", "w", 5)
        swept = table.sweep(10)
        self.assertEqual([g.resource for g in swept], ["alpha", "zeta"])
        self.assertEqual(len(table), 1)

    def test_sweep_with_nothing_expired_returns_empty(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w", 0)
        self.assertEqual(table.sweep(9), ())
        self.assertEqual(len(table), 1)

    def test_sweep_is_idempotent(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w", 0)
        self.assertEqual(len(table.sweep(10)), 1)
        self.assertEqual(table.sweep(10), ())

    def test_active_lists_live_leases_sorted_without_mutation(self) -> None:
        table = LeaseTable(10)
        table.acquire("b", "w", 0)
        table.acquire("a", "w", 5)
        live = table.active(9)
        self.assertEqual([g.resource for g in live], ["a", "b"])
        self.assertEqual(len(table), 2)

    def test_active_excludes_expired(self) -> None:
        table = LeaseTable(10)
        table.acquire("a", "w", 0)
        table.acquire("b", "w", 5)
        self.assertEqual([g.resource for g in table.active(10)], ["b"])

    def test_active_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable(1).active("0")

    def test_sweep_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable(1).sweep(None)

    def test_sweep_then_reacquire_gets_fresh_token(self) -> None:
        table = LeaseTable(10)
        old = table.acquire("a", "w1", 0)
        table.sweep(10)
        new = table.acquire("a", "w2", 10)
        self.assertGreater(new.token, old.token)


if __name__ == "__main__":
    unittest.main()
