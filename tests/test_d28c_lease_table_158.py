import dataclasses
import unittest

from repo_ready.d28c_lease_table_158 import (
    MAX_NAME_LENGTH,
    MAX_TICK,
    MAX_TTL,
    VARIANT,
    Lease,
    LeaseError,
    LeaseExpiredError,
    LeaseHeldError,
    LeaseNotFoundError,
    LeaseTable,
    StaleTokenError,
)


class LeaseTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.table = LeaseTable()


class TestVariant(unittest.TestCase):
    def test_variant_constant(self) -> None:
        self.assertEqual(VARIANT, "d28c-158")


class TestGrant(LeaseTestCase):
    def test_grant_returns_lease_fields(self) -> None:
        lease = self.table.grant("db", "w1", now=10, ttl=5)
        self.assertEqual(lease, Lease("db", "w1", 1, 10, 15))

    def test_first_token_is_one_and_tokens_increase(self) -> None:
        a = self.table.grant("a", "w1", now=0, ttl=1)
        b = self.table.grant("b", "w1", now=0, ttl=1)
        self.assertEqual((a.token, b.token), (1, 2))

    def test_held_resource_raises(self) -> None:
        self.table.grant("db", "w1", now=0, ttl=10)
        with self.assertRaises(LeaseHeldError):
            self.table.grant("db", "w2", now=9, ttl=10)

    def test_held_error_is_lease_error(self) -> None:
        self.assertTrue(issubclass(LeaseHeldError, LeaseError))

    def test_grant_at_exact_expiry_succeeds(self) -> None:
        self.table.grant("db", "w1", now=0, ttl=10)
        lease = self.table.grant("db", "w2", now=10, ttl=5)
        self.assertEqual(lease.worker, "w2")
        self.assertEqual(lease.token, 2)

    def test_failed_grant_does_not_consume_token(self) -> None:
        self.table.grant("db", "w1", now=0, ttl=10)
        with self.assertRaises(LeaseHeldError):
            self.table.grant("db", "w2", now=1, ttl=10)
        lease = self.table.grant("other", "w2", now=1, ttl=10)
        self.assertEqual(lease.token, 2)

    def test_boundary_ttl_one(self) -> None:
        lease = self.table.grant("db", "w1", now=0, ttl=1)
        self.assertEqual(lease.expires_at, 1)

    def test_boundary_max_ttl_and_tick(self) -> None:
        lease = self.table.grant("db", "w1", now=0, ttl=MAX_TTL)
        self.assertEqual(lease.expires_at, MAX_TTL)

    def test_boundary_now_zero(self) -> None:
        lease = self.table.grant("db", "w1", now=0, ttl=1)
        self.assertEqual(lease.granted_at, 0)

    def test_expires_past_max_tick_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("db", "w1", now=MAX_TICK, ttl=1)

    def test_now_above_max_tick_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("db", "w1", now=MAX_TICK + 1, ttl=1)

    def test_ttl_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("db", "w1", now=0, ttl=0)

    def test_ttl_above_max_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("db", "w1", now=0, ttl=MAX_TTL + 1)

    def test_negative_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("db", "w1", now=-1, ttl=1)

    def test_resource_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.table.grant(["db"], "w1", now=0, ttl=1)  # type: ignore[arg-type]

    def test_worker_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.table.grant("db", None, now=0, ttl=1)  # type: ignore[arg-type]

    def test_empty_resource_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("", "w1", now=0, ttl=1)

    def test_whitespace_worker_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("db", "   ", now=0, ttl=1)

    def test_overlong_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("x" * (MAX_NAME_LENGTH + 1), "w1", now=0, ttl=1)

    def test_max_length_name_accepted(self) -> None:
        lease = self.table.grant("x" * MAX_NAME_LENGTH, "w1", now=0, ttl=1)
        self.assertEqual(len(lease.resource), MAX_NAME_LENGTH)

    def test_bool_is_not_int(self) -> None:
        with self.assertRaises(TypeError):
            self.table.grant("db", "w1", now=True, ttl=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.table.grant("db", "w1", now=0, ttl=True)  # type: ignore[arg-type]

    def test_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.table.grant("db", "w1", now=1.0, ttl=1)  # type: ignore[arg-type]

    def test_str_subclass_name_rejected_type_strict(self) -> None:
        class Name(str):
            pass

        with self.assertRaises(TypeError):
            self.table.grant(Name("db"), "w1", now=0, ttl=1)

    def test_huge_int_rejected_without_overflow(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("db", "w1", now=10**400, ttl=1)
        with self.assertRaises(ValueError):
            self.table.grant("db", "w1", now=0, ttl=10**400)

    def test_invalid_grant_leaves_table_unchanged(self) -> None:
        with self.assertRaises(ValueError):
            self.table.grant("db", "w1", now=0, ttl=0)
        self.assertEqual(len(self.table), 0)
        self.assertEqual(self.table.grant("db", "w1", now=0, ttl=1).token, 1)


class TestRenew(LeaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.lease = self.table.grant("db", "w1", now=0, ttl=10)

    def test_renew_replaces_expiry(self) -> None:
        renewed = self.table.renew("db", self.lease.token, now=5, ttl=10)
        self.assertEqual(renewed, Lease("db", "w1", 1, 0, 15))
        self.assertEqual(self.table.get("db"), renewed)

    def test_renew_can_shorten_lease(self) -> None:
        renewed = self.table.renew("db", self.lease.token, now=1, ttl=2)
        self.assertEqual(renewed.expires_at, 3)

    def test_renew_keeps_token_and_worker(self) -> None:
        renewed = self.table.renew("db", self.lease.token, now=2, ttl=3)
        self.assertEqual((renewed.token, renewed.worker), (1, "w1"))

    def test_renew_at_last_active_tick(self) -> None:
        renewed = self.table.renew("db", self.lease.token, now=9, ttl=1)
        self.assertEqual(renewed.expires_at, 10)

    def test_renew_after_expiry_raises(self) -> None:
        with self.assertRaises(LeaseExpiredError):
            self.table.renew("db", self.lease.token, now=10, ttl=5)

    def test_expired_error_is_lease_error(self) -> None:
        self.assertTrue(issubclass(LeaseExpiredError, LeaseError))

    def test_renew_with_stale_token_raises(self) -> None:
        self.table.release("db", self.lease.token)
        self.table.grant("db", "w2", now=0, ttl=10)
        with self.assertRaises(StaleTokenError):
            self.table.renew("db", self.lease.token, now=1, ttl=5)

    def test_renew_unknown_resource_raises(self) -> None:
        with self.assertRaises(LeaseNotFoundError):
            self.table.renew("other", 1, now=1, ttl=5)

    def test_renew_now_before_grant_rejected(self) -> None:
        table = LeaseTable()
        lease = table.grant("db", "w1", now=10, ttl=5)
        with self.assertRaises(ValueError):
            table.renew("db", lease.token, now=9, ttl=5)

    def test_renew_invalid_token_rejected(self) -> None:
        for bad in (0, -1, True, "1", 1.0):
            with self.subTest(token=bad):
                with self.assertRaises((TypeError, ValueError)):
                    self.table.renew("db", bad, now=1, ttl=1)  # type: ignore[arg-type]

    def test_renew_invalid_ttl_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.renew("db", 1, now=1, ttl=0)
        with self.assertRaises(TypeError):
            self.table.renew("db", 1, now=1, ttl=[1])  # type: ignore[arg-type]

    def test_renew_overflow_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.renew("db", 1, now=MAX_TICK, ttl=1)

    def test_failed_renew_keeps_original_lease(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.renew("db", 99, now=1, ttl=50)
        self.assertEqual(self.table.get("db"), self.lease)


class TestValidate(LeaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.lease = self.table.grant("db", "w1", now=5, ttl=10)

    def test_validate_active_returns_lease(self) -> None:
        self.assertEqual(self.table.validate("db", 1, now=5), self.lease)
        self.assertEqual(self.table.validate("db", 1, now=14), self.lease)

    def test_validate_expired_raises(self) -> None:
        with self.assertRaises(LeaseExpiredError):
            self.table.validate("db", 1, now=15)

    def test_validate_before_grant_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.validate("db", 1, now=4)

    def test_validate_stale_token_raises(self) -> None:
        with self.assertRaises(StaleTokenError):
            self.table.validate("db", 2, now=6)

    def test_validate_unknown_resource_raises(self) -> None:
        with self.assertRaises(LeaseNotFoundError):
            self.table.validate("missing", 1, now=6)

    def test_validate_bad_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.table.validate("db", "1", now=6)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.table.validate("db", 1, now=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.table.validate("db", 0, now=6)

    def test_old_token_fenced_after_regrant(self) -> None:
        self.table.sweep(15)
        new = self.table.grant("db", "w2", now=15, ttl=5)
        with self.assertRaises(StaleTokenError):
            self.table.validate("db", self.lease.token, now=16)
        self.assertEqual(self.table.validate("db", new.token, now=16), new)


class TestRelease(LeaseTestCase):
    def test_release_returns_and_removes(self) -> None:
        lease = self.table.grant("db", "w1", now=0, ttl=10)
        self.assertEqual(self.table.release("db", lease.token), lease)
        self.assertIsNone(self.table.get("db"))
        self.assertEqual(len(self.table), 0)

    def test_release_allows_regrant(self) -> None:
        lease = self.table.grant("db", "w1", now=0, ttl=10)
        self.table.release("db", lease.token)
        self.assertEqual(self.table.grant("db", "w2", now=1, ttl=1).token, 2)

    def test_release_wrong_token_raises_and_keeps_lease(self) -> None:
        lease = self.table.grant("db", "w1", now=0, ttl=10)
        with self.assertRaises(StaleTokenError):
            self.table.release("db", lease.token + 1)
        self.assertEqual(self.table.get("db"), lease)

    def test_release_unknown_raises(self) -> None:
        with self.assertRaises(LeaseNotFoundError):
            self.table.release("db", 1)

    def test_release_expired_lease_still_allowed(self) -> None:
        lease = self.table.grant("db", "w1", now=0, ttl=1)
        self.assertEqual(self.table.release("db", lease.token), lease)

    def test_release_invalid_token_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.release("db", 0)
        with self.assertRaises(TypeError):
            self.table.release("db", False)  # type: ignore[arg-type]


class TestGet(LeaseTestCase):
    def test_get_missing_is_none(self) -> None:
        self.assertIsNone(self.table.get("db"))

    def test_get_returns_expired_lease_until_swept(self) -> None:
        lease = self.table.grant("db", "w1", now=0, ttl=1)
        self.assertEqual(self.table.get("db"), lease)

    def test_get_validates_resource(self) -> None:
        with self.assertRaises(TypeError):
            self.table.get(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.table.get("")


class TestSweep(LeaseTestCase):
    def test_sweep_empty_table(self) -> None:
        self.assertEqual(self.table.sweep(0), ())

    def test_sweep_removes_only_expired_sorted(self) -> None:
        self.table.grant("zeta", "w1", now=0, ttl=5)
        self.table.grant("alpha", "w2", now=0, ttl=5)
        self.table.grant("mid", "w3", now=0, ttl=50)
        removed = self.table.sweep(5)
        self.assertEqual([lease.resource for lease in removed], ["alpha", "zeta"])
        self.assertEqual([lease.resource for lease in self.table.active(5)], ["mid"])
        self.assertIsNone(self.table.get("zeta"))

    def test_sweep_before_expiry_removes_nothing(self) -> None:
        self.table.grant("db", "w1", now=0, ttl=5)
        self.assertEqual(self.table.sweep(4), ())
        self.assertEqual(len(self.table), 1)

    def test_sweep_is_idempotent(self) -> None:
        self.table.grant("db", "w1", now=0, ttl=5)
        self.assertEqual(len(self.table.sweep(5)), 1)
        self.assertEqual(self.table.sweep(5), ())

    def test_sweep_at_max_tick(self) -> None:
        self.table.grant("db", "w1", now=0, ttl=MAX_TTL)
        self.assertEqual(self.table.sweep(MAX_TTL - 1), ())
        self.assertEqual(len(self.table.sweep(MAX_TICK)), 1)

    def test_sweep_invalid_now(self) -> None:
        with self.assertRaises(TypeError):
            self.table.sweep("1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.table.sweep(-1)


class TestActive(LeaseTestCase):
    def test_active_empty(self) -> None:
        self.assertEqual(self.table.active(0), ())

    def test_active_sorted_and_excludes_expired(self) -> None:
        self.table.grant("c", "w1", now=0, ttl=10)
        self.table.grant("a", "w2", now=0, ttl=2)
        self.table.grant("b", "w3", now=0, ttl=10)
        names = [lease.resource for lease in self.table.active(1)]
        self.assertEqual(names, ["a", "b", "c"])
        names = [lease.resource for lease in self.table.active(2)]
        self.assertEqual(names, ["b", "c"])

    def test_active_does_not_remove(self) -> None:
        self.table.grant("db", "w1", now=0, ttl=1)
        self.assertEqual(self.table.active(5), ())
        self.assertEqual(len(self.table), 1)

    def test_active_invalid_now(self) -> None:
        with self.assertRaises(TypeError):
            self.table.active(1.5)  # type: ignore[arg-type]


class TestLeaseRecord(unittest.TestCase):
    def test_is_active_boundaries(self) -> None:
        lease = Lease("db", "w1", 1, 5, 10)
        self.assertFalse(lease.is_active(4))
        self.assertTrue(lease.is_active(5))
        self.assertTrue(lease.is_active(9))
        self.assertFalse(lease.is_active(10))

    def test_lease_is_frozen(self) -> None:
        lease = Lease("db", "w1", 1, 5, 10)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lease.token = 2  # type: ignore[misc]


class TestDeterminism(LeaseTestCase):
    def test_same_sequence_same_results(self) -> None:
        def run() -> tuple:
            table = LeaseTable()
            out = []
            out.append(table.grant("b", "w1", now=0, ttl=3))
            out.append(table.grant("a", "w2", now=1, ttl=1))
            out.append(table.sweep(2))
            out.append(table.active(2))
            return tuple(out)

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
