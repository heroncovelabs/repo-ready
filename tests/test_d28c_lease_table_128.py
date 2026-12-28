import dataclasses
import unittest

from repo_ready.d28c_lease_table_128 import (
    MAX_TICK,
    Lease,
    LeaseConflictError,
    LeaseError,
    LeaseTable,
    StaleLeaseError,
    lease_from_record,
)


def record(**overrides):
    base = {"resource": "db", "holder": "w1", "token": 1, "granted_at": 0, "expires_at": 10}
    base.update(overrides)
    return base


class TestGrant(unittest.TestCase):
    def test_grant_returns_lease_with_expected_fields(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", 5, 10)
        self.assertEqual(lease, Lease("db", "w1", 1, 5, 15))
        self.assertEqual(len(table), 1)

    def test_tokens_strictly_increase_across_resources(self) -> None:
        table = LeaseTable()
        first = table.grant("a", "w1", 0, 5)
        second = table.grant("b", "w2", 0, 5)
        self.assertLess(first.token, second.token)

    def test_grant_conflicts_with_active_lease(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 10)
        with self.assertRaises(LeaseConflictError):
            table.grant("db", "w2", 9, 10)

    def test_grant_same_holder_while_active_still_conflicts(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 10)
        with self.assertRaises(LeaseConflictError):
            table.grant("db", "w1", 1, 10)

    def test_expired_lease_can_be_replaced_with_larger_token(self) -> None:
        table = LeaseTable()
        old = table.grant("db", "w1", 0, 10)
        new = table.grant("db", "w2", 10, 10)
        self.assertEqual(new.holder, "w2")
        self.assertGreater(new.token, old.token)

    def test_grant_after_sweep_succeeds(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 10)
        table.sweep(20)
        self.assertEqual(table.grant("db", "w2", 20, 1).holder, "w2")

    def test_ttl_one_is_minimum(self) -> None:
        lease = LeaseTable().grant("db", "w1", 0, 1)
        self.assertEqual(lease.expires_at, 1)

    def test_zero_now_is_allowed(self) -> None:
        self.assertEqual(LeaseTable().grant("db", "w1", 0, 3).granted_at, 0)

    def test_max_tick_boundary_expiry(self) -> None:
        lease = LeaseTable().grant("db", "w1", MAX_TICK - 1, 1)
        self.assertEqual(lease.expires_at, MAX_TICK)

    def test_expiry_past_max_tick_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("db", "w1", MAX_TICK, 1)

    def test_grant_failure_does_not_consume_token(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 10)
        with self.assertRaises(LeaseConflictError):
            table.grant("db", "w2", 0, 10)
        self.assertEqual(table.grant("other", "w3", 0, 10).token, 2)


class TestGrantValidation(unittest.TestCase):
    def test_empty_resource_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("", "w1", 0, 1)

    def test_whitespace_resource_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("  ", "w1", 0, 1)

    def test_empty_holder_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("db", "", 0, 1)

    def test_non_string_resource_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().grant(["db"], "w1", 0, 1)

    def test_non_string_holder_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().grant("db", None, 0, 1)

    def test_bool_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().grant("db", "w1", True, 1)

    def test_float_ttl_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().grant("db", "w1", 0, 1.0)

    def test_zero_ttl_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("db", "w1", 0, 0)

    def test_negative_ttl_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("db", "w1", 0, -5)

    def test_negative_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("db", "w1", -1, 5)

    def test_huge_integer_rejected_without_overflow(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("db", "w1", 10**30, 1)

    def test_huge_ttl_rejected_without_overflow(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("db", "w1", 0, 10**30)

    def test_none_ttl_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().grant("db", "w1", 0, None)


class TestRenew(unittest.TestCase):
    def test_renew_extends_expiry_and_keeps_token(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        renewed = table.renew("db", "w1", granted.token, 5, 10)
        self.assertEqual(renewed.token, granted.token)
        self.assertEqual(renewed.granted_at, 0)
        self.assertEqual(renewed.expires_at, 15)

    def test_renew_after_expiry_rejected(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        with self.assertRaises(StaleLeaseError):
            table.renew("db", "w1", granted.token, 10, 10)

    def test_renew_with_wrong_holder_rejected(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        with self.assertRaises(StaleLeaseError):
            table.renew("db", "w2", granted.token, 1, 10)

    def test_renew_with_stale_token_rejected(self) -> None:
        table = LeaseTable()
        old = table.grant("db", "w1", 0, 10)
        table.sweep(10)
        table.grant("db", "w1", 10, 10)
        with self.assertRaises(StaleLeaseError):
            table.renew("db", "w1", old.token, 11, 10)

    def test_renew_unknown_resource_rejected(self) -> None:
        with self.assertRaises(StaleLeaseError):
            LeaseTable().renew("db", "w1", 1, 0, 10)

    def test_renew_validates_ttl_type(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        with self.assertRaises(TypeError):
            table.renew("db", "w1", granted.token, 1, "10")

    def test_renew_validates_token_type(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 10)
        with self.assertRaises(TypeError):
            table.renew("db", "w1", "1", 1, 10)

    def test_renew_zero_token_rejected(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 10)
        with self.assertRaises(ValueError):
            table.renew("db", "w1", 0, 1, 10)

    def test_renew_past_max_tick_rejected(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", MAX_TICK - 5, 3)
        with self.assertRaises(ValueError):
            table.renew("db", "w1", granted.token, MAX_TICK - 4, 10)


class TestRelease(unittest.TestCase):
    def test_release_returns_lease_and_frees_resource(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        self.assertEqual(table.release("db", "w1", granted.token, 1), granted)
        self.assertEqual(len(table), 0)
        self.assertEqual(table.grant("db", "w2", 1, 5).holder, "w2")

    def test_release_wrong_holder_rejected(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        with self.assertRaises(StaleLeaseError):
            table.release("db", "w2", granted.token, 1)
        self.assertEqual(len(table), 1)

    def test_release_expired_rejected(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        with self.assertRaises(StaleLeaseError):
            table.release("db", "w1", granted.token, 10)

    def test_release_twice_rejected(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        table.release("db", "w1", granted.token, 1)
        with self.assertRaises(StaleLeaseError):
            table.release("db", "w1", granted.token, 1)

    def test_release_validates_now(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        with self.assertRaises(TypeError):
            table.release("db", "w1", granted.token, 1.5)


class TestFencing(unittest.TestCase):
    def test_current_token_is_current(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        self.assertTrue(table.is_current("db", granted.token, 9))
        table.fence("db", granted.token, 9)

    def test_token_not_current_after_expiry(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        self.assertFalse(table.is_current("db", granted.token, 10))
        with self.assertRaises(StaleLeaseError):
            table.fence("db", granted.token, 10)

    def test_superseded_token_is_stale(self) -> None:
        table = LeaseTable()
        old = table.grant("db", "w1", 0, 10)
        table.sweep(10)
        new = table.grant("db", "w2", 10, 10)
        self.assertFalse(table.is_current("db", old.token, 11))
        self.assertTrue(table.is_current("db", new.token, 11))
        with self.assertRaises(StaleLeaseError):
            table.fence("db", old.token, 11)

    def test_unknown_resource_is_not_current(self) -> None:
        self.assertFalse(LeaseTable().is_current("db", 1, 0))

    def test_is_current_validates_arguments(self) -> None:
        table = LeaseTable()
        with self.assertRaises(TypeError):
            table.is_current("db", 1.0, 0)
        with self.assertRaises(ValueError):
            table.is_current("db", 0, 0)
        with self.assertRaises(TypeError):
            table.is_current(None, 1, 0)
        with self.assertRaises(ValueError):
            table.is_current("db", 1, -1)

    def test_fence_validates_arguments(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().fence("db", True, 0)


class TestSweepAndActive(unittest.TestCase):
    def test_empty_table_sweep_returns_empty_tuple(self) -> None:
        self.assertEqual(LeaseTable().sweep(0), ())

    def test_empty_table_active_returns_empty_tuple(self) -> None:
        self.assertEqual(LeaseTable().active(0), ())

    def test_sweep_removes_only_expired_leases(self) -> None:
        table = LeaseTable()
        table.grant("a", "w1", 0, 5)
        table.grant("b", "w2", 0, 20)
        expired = table.sweep(5)
        self.assertEqual([lease.resource for lease in expired], ["a"])
        self.assertEqual([lease.resource for lease in table.snapshot()], ["b"])

    def test_sweep_order_is_by_expiry_then_resource(self) -> None:
        table = LeaseTable()
        table.grant("c", "w1", 0, 5)
        table.grant("a", "w2", 0, 7)
        table.grant("b", "w3", 0, 5)
        expired = table.sweep(100)
        self.assertEqual([(lease.expires_at, lease.resource) for lease in expired], [(5, "b"), (5, "c"), (7, "a")])
        self.assertEqual(len(table), 0)

    def test_sweep_is_idempotent(self) -> None:
        table = LeaseTable()
        table.grant("a", "w1", 0, 5)
        table.sweep(5)
        self.assertEqual(table.sweep(5), ())

    def test_sweep_at_zero_removes_nothing(self) -> None:
        table = LeaseTable()
        table.grant("a", "w1", 0, 5)
        self.assertEqual(table.sweep(0), ())
        self.assertEqual(len(table), 1)

    def test_active_is_sorted_by_resource_and_excludes_expired(self) -> None:
        table = LeaseTable()
        table.grant("zeta", "w1", 0, 50)
        table.grant("alpha", "w2", 0, 50)
        table.grant("mid", "w3", 0, 5)
        names = [lease.resource for lease in table.active(10)]
        self.assertEqual(names, ["alpha", "zeta"])
        self.assertEqual(len(table), 3)

    def test_active_does_not_mutate(self) -> None:
        table = LeaseTable()
        table.grant("a", "w1", 0, 5)
        table.active(100)
        self.assertEqual(len(table), 1)

    def test_sweep_validates_now(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().sweep("0")
        with self.assertRaises(ValueError):
            LeaseTable().sweep(-1)

    def test_active_validates_now(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().active(None)
        with self.assertRaises(ValueError):
            LeaseTable().active(MAX_TICK + 1)

    def test_snapshot_sorted_by_resource(self) -> None:
        table = LeaseTable()
        table.grant("b", "w1", 0, 5)
        table.grant("a", "w2", 0, 5)
        self.assertEqual([lease.resource for lease in table.snapshot()], ["a", "b"])


class TestFromRecords(unittest.TestCase):
    def test_empty_records_gives_empty_table(self) -> None:
        self.assertEqual(len(LeaseTable.from_records([])), 0)

    def test_restored_table_resumes_token_counter(self) -> None:
        table = LeaseTable.from_records([record(token=7)])
        self.assertEqual(table.grant("other", "w2", 0, 5).token, 8)

    def test_restored_leases_are_fenced(self) -> None:
        table = LeaseTable.from_records([record(token=3, expires_at=10)])
        self.assertTrue(table.is_current("db", 3, 9))
        self.assertFalse(table.is_current("db", 2, 9))

    def test_restored_order_is_independent_of_input_order(self) -> None:
        a = record(resource="a", token=1)
        b = record(resource="b", token=2)
        self.assertEqual(
            LeaseTable.from_records([a, b]).snapshot(),
            LeaseTable.from_records([b, a]).snapshot(),
        )

    def test_duplicate_resource_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable.from_records([record(token=1), record(token=2)])

    def test_duplicate_token_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable.from_records([record(resource="a", token=1), record(resource="b", token=1)])

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable.from_records(5)

    def test_string_records_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable.from_records("abc")

    def test_mapping_records_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable.from_records({"resource": "db"})

    def test_malformed_record_in_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable.from_records([record(), "not a record"])


class TestLeaseFromRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        self.assertEqual(lease_from_record(record()), Lease("db", "w1", 1, 0, 10))

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            lease_from_record(["db", "w1", 1, 0, 10])

    def test_missing_field_rejected(self) -> None:
        bad = record()
        del bad["holder"]
        with self.assertRaises(ValueError):
            lease_from_record(bad)

    def test_unknown_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            lease_from_record(record(extra=1))

    def test_non_string_key_rejected_as_unknown_field(self) -> None:
        bad = record()
        bad[3] = "x"
        with self.assertRaises(ValueError):
            lease_from_record(bad)

    def test_expiry_not_after_grant_rejected(self) -> None:
        with self.assertRaises(ValueError):
            lease_from_record(record(granted_at=5, expires_at=5))

    def test_bool_token_rejected(self) -> None:
        with self.assertRaises(TypeError):
            lease_from_record(record(token=True))

    def test_list_resource_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            lease_from_record(record(resource=["db"]))

    def test_list_holder_rejected(self) -> None:
        with self.assertRaises(TypeError):
            lease_from_record(record(holder=["w1"]))

    def test_huge_integer_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            lease_from_record(record(expires_at=10**30))

    def test_float_field_rejected(self) -> None:
        with self.assertRaises(TypeError):
            lease_from_record(record(granted_at=0.0))


class TestLeaseModel(unittest.TestCase):
    def test_lease_is_frozen(self) -> None:
        lease = Lease("db", "w1", 1, 0, 10)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.holder = "w2"  # type: ignore[misc]

    def test_is_active_boundaries(self) -> None:
        lease = Lease("db", "w1", 1, 0, 10)
        self.assertTrue(lease.is_active(0))
        self.assertTrue(lease.is_active(9))
        self.assertFalse(lease.is_active(10))

    def test_is_active_validates_now(self) -> None:
        with self.assertRaises(TypeError):
            Lease("db", "w1", 1, 0, 10).is_active(1.0)

    def test_errors_share_base_class(self) -> None:
        self.assertTrue(issubclass(LeaseConflictError, LeaseError))
        self.assertTrue(issubclass(StaleLeaseError, LeaseError))


if __name__ == "__main__":
    unittest.main()
