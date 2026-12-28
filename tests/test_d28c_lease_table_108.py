import dataclasses
import unittest

from repo_ready.d28c_lease_table_108 import (
    MAX_TICK,
    Lease,
    LeaseError,
    LeaseTable,
    grant_lease,
)


class TestGrant(unittest.TestCase):
    def test_grant_returns_lease_with_expected_fields(self) -> None:
        table = LeaseTable()
        lease = table.grant("w1", 10, 5)
        self.assertEqual(lease, Lease("w1", 1, 10, 15))
        self.assertEqual(len(table), 1)
        self.assertIn("w1", table)

    def test_tokens_strictly_increase_across_workers(self) -> None:
        table = LeaseTable()
        tokens = [table.grant(f"w{i}", 0, 10).token for i in range(5)]
        self.assertEqual(tokens, [1, 2, 3, 4, 5])

    def test_second_grant_while_active_is_refused(self) -> None:
        table = LeaseTable()
        table.grant("w1", 0, 10)
        with self.assertRaises(LeaseError):
            table.grant("w1", 9, 10)

    def test_grant_after_expiry_without_sweep_replaces_lease_with_new_token(self) -> None:
        table = LeaseTable()
        first = table.grant("w1", 0, 10)
        second = table.grant("w1", 10, 10)
        self.assertGreater(second.token, first.token)
        self.assertEqual(len(table), 1)

    def test_tokens_not_reused_after_release(self) -> None:
        table = LeaseTable()
        first = table.grant("w1", 0, 10)
        table.release("w1", first.token, 1)
        second = table.grant("w1", 2, 10)
        self.assertGreater(second.token, first.token)

    def test_ttl_one_is_minimum_valid_duration(self) -> None:
        table = LeaseTable()
        lease = table.grant("w1", 0, 1)
        self.assertTrue(lease.is_active(0))
        self.assertFalse(lease.is_active(1))

    def test_grant_rejects_zero_ttl(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("w1", 0, 0)

    def test_grant_rejects_negative_ttl(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("w1", 0, -1)

    def test_grant_rejects_expiry_beyond_max_tick(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("w1", MAX_TICK, 1)

    def test_grant_accepts_expiry_exactly_at_max_tick(self) -> None:
        lease = LeaseTable().grant("w1", MAX_TICK - 1, 1)
        self.assertEqual(lease.expires_at, MAX_TICK)

    def test_grant_rejects_float_ttl(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().grant("w1", 0, 1.0)

    def test_grant_rejects_bool_now(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().grant("w1", True, 1)

    def test_grant_rejects_non_str_worker_id(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().grant(["w1"], 0, 1)  # type: ignore[arg-type]

    def test_grant_rejects_empty_worker_id(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("", 0, 1)

    def test_grant_rejects_padded_worker_id(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant(" w1", 0, 1)

    def test_grant_rejects_negative_now(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("w1", -1, 1)

    def test_grant_rejects_huge_int_without_overflow_error(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("w1", 10**30, 1)


class TestRenewAndRelease(unittest.TestCase):
    def test_renew_extends_expiry_and_keeps_token(self) -> None:
        table = LeaseTable()
        lease = table.grant("w1", 0, 10)
        renewed = table.renew("w1", lease.token, 5, 10)
        self.assertEqual(renewed.token, lease.token)
        self.assertEqual(renewed.expires_at, 15)
        self.assertTrue(renewed.is_active(14))

    def test_renew_with_stale_token_is_refused(self) -> None:
        table = LeaseTable()
        old = table.grant("w1", 0, 10)
        table.release("w1", old.token, 1)
        table.grant("w1", 2, 10)
        with self.assertRaises(LeaseError):
            table.renew("w1", old.token, 3, 10)

    def test_renew_after_expiry_is_refused(self) -> None:
        table = LeaseTable()
        lease = table.grant("w1", 0, 10)
        with self.assertRaises(LeaseError):
            table.renew("w1", lease.token, 10, 10)

    def test_renew_unknown_worker_is_refused(self) -> None:
        with self.assertRaises(LeaseError):
            LeaseTable().renew("ghost", 1, 0, 1)

    def test_renew_rejects_zero_token(self) -> None:
        table = LeaseTable()
        table.grant("w1", 0, 10)
        with self.assertRaises(ValueError):
            table.renew("w1", 0, 1, 1)

    def test_renew_rejects_bool_token(self) -> None:
        table = LeaseTable()
        table.grant("w1", 0, 10)
        with self.assertRaises(TypeError):
            table.renew("w1", True, 1, 1)

    def test_release_frees_worker(self) -> None:
        table = LeaseTable()
        lease = table.grant("w1", 0, 10)
        released = table.release("w1", lease.token, 1)
        self.assertEqual(released, lease)
        self.assertNotIn("w1", table)
        self.assertEqual(len(table), 0)

    def test_release_with_stale_token_is_refused_and_keeps_lease(self) -> None:
        table = LeaseTable()
        lease = table.grant("w1", 0, 10)
        with self.assertRaises(LeaseError):
            table.release("w1", lease.token + 1, 1)
        self.assertIsNotNone(table.get("w1", 1))

    def test_release_unknown_worker_is_refused(self) -> None:
        with self.assertRaises(LeaseError):
            LeaseTable().release("ghost", 1, 0)


class TestFencing(unittest.TestCase):
    def test_current_token_is_accepted(self) -> None:
        table = LeaseTable()
        lease = table.grant("w1", 0, 10)
        self.assertTrue(table.is_current("w1", lease.token, 9))

    def test_expired_token_is_rejected_even_before_sweep(self) -> None:
        table = LeaseTable()
        lease = table.grant("w1", 0, 10)
        self.assertFalse(table.is_current("w1", lease.token, 10))

    def test_superseded_token_is_rejected(self) -> None:
        table = LeaseTable()
        old = table.grant("w1", 0, 5)
        new = table.grant("w1", 5, 5)
        self.assertFalse(table.is_current("w1", old.token, 6))
        self.assertTrue(table.is_current("w1", new.token, 6))

    def test_unknown_worker_is_not_current(self) -> None:
        self.assertFalse(LeaseTable().is_current("ghost", 1, 0))

    def test_is_current_rejects_bad_token_type(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().is_current("w1", "1", 0)

    def test_get_returns_none_when_expired(self) -> None:
        table = LeaseTable()
        table.grant("w1", 0, 10)
        self.assertIsNone(table.get("w1", 10))


class TestSweep(unittest.TestCase):
    def test_sweep_on_empty_table_returns_empty_list(self) -> None:
        self.assertEqual(LeaseTable().sweep(100), [])

    def test_sweep_removes_only_expired_leases(self) -> None:
        table = LeaseTable()
        table.grant("a", 0, 5)
        keep = table.grant("b", 0, 50)
        expired = table.sweep(5)
        self.assertEqual([lease.worker_id for lease in expired], ["a"])
        self.assertEqual(len(table), 1)
        self.assertEqual(table.get("b", 5), keep)

    def test_sweep_boundary_expiry_is_inclusive_of_expires_at(self) -> None:
        table = LeaseTable()
        table.grant("a", 0, 5)
        self.assertEqual(table.sweep(4), [])
        self.assertEqual(len(table.sweep(5)), 1)

    def test_sweep_orders_by_expiry_then_worker_id(self) -> None:
        table = LeaseTable()
        table.grant("c", 0, 5)
        table.grant("a", 0, 5)
        table.grant("b", 0, 3)
        expired = table.sweep(10)
        self.assertEqual([(x.expires_at, x.worker_id) for x in expired], [(3, "b"), (5, "a"), (5, "c")])

    def test_sweep_rejects_negative_now(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().sweep(-1)

    def test_sweep_rejects_float_now(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().sweep(1.5)  # type: ignore[arg-type]


class TestActive(unittest.TestCase):
    def test_active_is_sorted_by_worker_id_and_excludes_expired(self) -> None:
        table = LeaseTable()
        table.grant("z", 0, 10)
        table.grant("m", 0, 10)
        table.grant("a", 0, 2)
        active = table.active(5)
        self.assertEqual([lease.worker_id for lease in active], ["m", "z"])
        self.assertIsInstance(active, tuple)

    def test_active_on_empty_table(self) -> None:
        self.assertEqual(LeaseTable().active(0), ())

    def test_active_does_not_remove_expired_leases(self) -> None:
        table = LeaseTable()
        table.grant("a", 0, 1)
        table.active(5)
        self.assertEqual(len(table), 1)


class TestGrantLease(unittest.TestCase):
    def test_grants_all_and_returns_sorted(self) -> None:
        table = LeaseTable()
        leases = grant_lease(table, ["c", "a", "b"], 0, 10)
        self.assertEqual([lease.worker_id for lease in leases], ["a", "b", "c"])
        self.assertEqual(len(table), 3)

    def test_empty_request_grants_nothing(self) -> None:
        table = LeaseTable()
        self.assertEqual(grant_lease(table, [], 0, 10), ())
        self.assertEqual(len(table), 0)

    def test_duplicate_ids_are_refused_without_changes(self) -> None:
        table = LeaseTable()
        with self.assertRaises(LeaseError):
            grant_lease(table, ["a", "a"], 0, 10)
        self.assertEqual(len(table), 0)

    def test_malformed_entry_leaves_table_unchanged(self) -> None:
        table = LeaseTable()
        with self.assertRaises(TypeError):
            grant_lease(table, ["a", 7], 0, 10)
        self.assertEqual(len(table), 0)

    def test_active_conflict_leaves_table_unchanged(self) -> None:
        table = LeaseTable()
        table.grant("b", 0, 10)
        with self.assertRaises(LeaseError):
            grant_lease(table, ["a", "b"], 1, 10)
        self.assertEqual(len(table), 1)
        self.assertNotIn("a", table)

    def test_rejects_string_as_worker_ids(self) -> None:
        with self.assertRaises(TypeError):
            grant_lease(LeaseTable(), "abc", 0, 1)

    def test_rejects_non_iterable_worker_ids(self) -> None:
        with self.assertRaises(TypeError):
            grant_lease(LeaseTable(), 5, 0, 1)  # type: ignore[arg-type]

    def test_rejects_non_table(self) -> None:
        with self.assertRaises(TypeError):
            grant_lease(None, ["a"], 0, 1)  # type: ignore[arg-type]

    def test_rejects_zero_ttl(self) -> None:
        with self.assertRaises(ValueError):
            grant_lease(LeaseTable(), ["a"], 0, 0)

    def test_rejects_expiry_overflow_without_changes(self) -> None:
        table = LeaseTable()
        with self.assertRaises(ValueError):
            grant_lease(table, ["a"], MAX_TICK, 1)
        self.assertEqual(len(table), 0)


class TestLeaseRecord(unittest.TestCase):
    def test_lease_is_frozen(self) -> None:
        lease = Lease("w1", 1, 0, 5)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.token = 2  # type: ignore[misc]

    def test_lease_rejects_expiry_not_after_grant(self) -> None:
        with self.assertRaises(ValueError):
            Lease("w1", 1, 5, 5)

    def test_lease_rejects_zero_token(self) -> None:
        with self.assertRaises(ValueError):
            Lease("w1", 0, 0, 5)

    def test_lease_rejects_float_token(self) -> None:
        with self.assertRaises(TypeError):
            Lease("w1", 1.0, 0, 5)  # type: ignore[arg-type]

    def test_is_active_rejects_float_now(self) -> None:
        with self.assertRaises(TypeError):
            Lease("w1", 1, 0, 5).is_active(2.0)  # type: ignore[arg-type]

    def test_is_active_boundaries(self) -> None:
        lease = Lease("w1", 1, 3, 6)
        self.assertFalse(lease.is_active(2))
        self.assertTrue(lease.is_active(3))
        self.assertTrue(lease.is_active(5))
        self.assertFalse(lease.is_active(6))


class TestDeterminism(unittest.TestCase):
    def test_same_script_produces_same_result(self) -> None:
        def run() -> list:
            table = LeaseTable()
            out = [table.grant("b", 0, 4), table.grant("a", 1, 2)]
            out.append(table.renew("b", out[0].token, 3, 5))
            out.extend(table.sweep(4))
            out.extend(table.active(4))
            return out

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
