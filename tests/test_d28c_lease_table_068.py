import dataclasses
import unittest

from repo_ready.d28c_lease_table_068 import Lease, LeaseError, LeaseTable


class TestGrant(unittest.TestCase):
    def test_grant_returns_lease_with_expected_fields(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", 10, 5)
        self.assertEqual(lease, Lease(resource="db", owner="w1", token=1, granted_at=10, expires_at=15))
        self.assertEqual(len(table), 1)

    def test_tokens_strictly_increase_across_resources(self) -> None:
        table = LeaseTable()
        a = table.grant("a", "w1", 0, 5)
        b = table.grant("b", "w2", 0, 5)
        self.assertEqual((a.token, b.token), (1, 2))

    def test_grant_refused_while_held_by_active_lease(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 10)
        with self.assertRaises(LeaseError):
            table.grant("db", "w2", 5, 10)

    def test_same_owner_cannot_regrant_active_lease(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 10)
        with self.assertRaises(LeaseError):
            table.grant("db", "w1", 1, 10)

    def test_grant_allowed_after_expiry_with_new_token(self) -> None:
        table = LeaseTable()
        first = table.grant("db", "w1", 0, 5)
        second = table.grant("db", "w2", 5, 5)
        self.assertEqual(second.owner, "w2")
        self.assertGreater(second.token, first.token)

    def test_expiry_boundary_is_exclusive(self) -> None:
        lease = Lease("db", "w1", 1, 0, 5)
        self.assertTrue(lease.is_active(4))
        self.assertFalse(lease.is_active(5))

    def test_zero_now_is_allowed(self) -> None:
        self.assertEqual(LeaseTable().grant("db", "w1", 0, 1).expires_at, 1)


class TestRenew(unittest.TestCase):
    def test_renew_extends_from_now_and_keeps_token(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        renewed = table.renew("db", "w1", granted.token, 8, 10)
        self.assertEqual(renewed.token, granted.token)
        self.assertEqual(renewed.expires_at, 18)

    def test_renew_expired_lease_refused(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 5)
        with self.assertRaises(LeaseError):
            table.renew("db", "w1", granted.token, 5, 5)

    def test_renew_by_other_owner_refused(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 5)
        with self.assertRaises(LeaseError):
            table.renew("db", "w2", granted.token, 1, 5)

    def test_renew_with_stale_token_refused(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 5)
        with self.assertRaises(LeaseError):
            table.renew("db", "w1", 99, 1, 5)

    def test_renew_missing_resource_refused(self) -> None:
        with self.assertRaises(LeaseError):
            LeaseTable().renew("db", "w1", 1, 0, 5)


class TestRelease(unittest.TestCase):
    def test_release_frees_resource(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        self.assertEqual(table.release("db", "w1", granted.token, 1), granted)
        self.assertEqual(len(table), 0)
        self.assertEqual(table.grant("db", "w2", 1, 10).owner, "w2")

    def test_release_with_wrong_owner_refused(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        with self.assertRaises(LeaseError):
            table.release("db", "w2", granted.token, 1)
        self.assertEqual(len(table), 1)

    def test_release_with_stale_token_refused(self) -> None:
        table = LeaseTable()
        table.grant("db", "w1", 0, 10)
        with self.assertRaises(LeaseError):
            table.release("db", "w1", 99, 1)

    def test_release_expired_lease_refused(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 5)
        with self.assertRaises(LeaseError):
            table.release("db", "w1", granted.token, 5)


class TestSweepAndActive(unittest.TestCase):
    def test_sweep_empty_table_returns_empty_tuple(self) -> None:
        self.assertEqual(LeaseTable().sweep(0), ())

    def test_sweep_removes_only_expired_sorted_by_resource(self) -> None:
        table = LeaseTable()
        table.grant("zeta", "w1", 0, 3)
        table.grant("alpha", "w2", 0, 3)
        table.grant("mid", "w3", 0, 10)
        removed = table.sweep(3)
        self.assertEqual([lease.resource for lease in removed], ["alpha", "zeta"])
        self.assertEqual(len(table), 1)
        self.assertEqual(table.sweep(3), ())

    def test_active_sorted_and_excludes_expired(self) -> None:
        table = LeaseTable()
        table.grant("c", "w1", 0, 10)
        table.grant("a", "w2", 0, 2)
        table.grant("b", "w3", 0, 10)
        self.assertEqual([lease.resource for lease in table.active(2)], ["b", "c"])

    def test_active_does_not_mutate_table(self) -> None:
        table = LeaseTable()
        table.grant("a", "w1", 0, 1)
        self.assertEqual(table.active(5), ())
        self.assertEqual(len(table), 1)


class TestFencing(unittest.TestCase):
    def test_current_token_accepted(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        self.assertEqual(table.require_fence("db", granted.token, 5), granted)

    def test_stale_token_after_regrant_rejected(self) -> None:
        table = LeaseTable()
        old = table.grant("db", "w1", 0, 5)
        table.grant("db", "w2", 5, 5)
        with self.assertRaises(LeaseError):
            table.require_fence("db", old.token, 6)

    def test_token_of_expired_lease_rejected(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 5)
        with self.assertRaises(LeaseError):
            table.require_fence("db", granted.token, 5)

    def test_unknown_resource_rejected(self) -> None:
        with self.assertRaises(LeaseError):
            LeaseTable().require_fence("db", 1, 0)

    def test_forged_token_rejected(self) -> None:
        table = LeaseTable()
        granted = table.grant("db", "w1", 0, 10)
        with self.assertRaises(LeaseError):
            table.require_fence("db", granted.token + 1, 1)


class TestInvalidInput(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()

    def test_resource_wrong_type_is_type_error(self) -> None:
        for bad in (None, 1, b"db", ["db"], ("db",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                self.table.grant(bad, "w1", 0, 1)

    def test_owner_wrong_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            self.table.grant("db", ["w1"], 0, 1)

    def test_empty_or_padded_names_are_value_errors(self) -> None:
        for bad in ("", "   ", " db", "db "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.table.grant(bad, "w1", 0, 1)
        with self.assertRaises(ValueError):
            self.table.grant("db", "", 0, 1)

    def test_now_float_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            self.table.grant("db", "w1", 1.0, 1)

    def test_bool_rejected_for_ints(self) -> None:
        with self.assertRaises(TypeError):
            self.table.grant("db", "w1", True, 1)
        with self.assertRaises(TypeError):
            self.table.grant("db", "w1", 0, False)
        with self.assertRaises(TypeError):
            self.table.sweep(True)

    def test_negative_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("db", "w1", -1, 1)
        with self.assertRaises(ValueError):
            self.table.active(-1)

    def test_non_positive_ttl_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("db", "w1", 0, 0)
        with self.assertRaises(ValueError):
            self.table.grant("db", "w1", 0, -3)

    def test_ttl_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.table.grant("db", "w1", 0, "5")
        with self.assertRaises(TypeError):
            self.table.grant("db", "w1", 0, None)

    def test_token_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            self.table.release("db", "w1", 0, 0)
        with self.assertRaises(TypeError):
            self.table.require_fence("db", "1", 0)

    def test_huge_int_is_accepted_without_overflow(self) -> None:
        big = 10**30
        lease = self.table.grant("db", "w1", big, big)
        self.assertEqual(lease.expires_at, 2 * big)

    def test_invalid_input_does_not_change_table(self) -> None:
        self.table.grant("db", "w1", 0, 10)
        with self.assertRaises(TypeError):
            self.table.renew("db", "w1", 1, 0, 1.5)
        self.assertEqual(len(self.table), 1)
        self.assertEqual(self.table.active(0)[0].expires_at, 10)


class TestLeaseDataclass(unittest.TestCase):
    def test_lease_is_frozen(self) -> None:
        lease = Lease("db", "w1", 1, 0, 5)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.owner = "w2"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
