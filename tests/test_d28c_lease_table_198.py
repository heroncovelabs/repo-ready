import dataclasses
import unittest

from repo_ready.d28c_lease_table_198 import (
    LeaseConflictError,
    LeaseError,
    LeaseRecord,
    LeaseTable,
    StaleLeaseError,
)


class GrantTests(unittest.TestCase):
    def test_grant_returns_record_with_first_token(self) -> None:
        table = LeaseTable()
        record = table.grant("w1", 10, 5)
        self.assertEqual(record, LeaseRecord("w1", 1, 10, 15))
        self.assertEqual(len(table), 1)

    def test_tokens_strictly_increase_across_workers(self) -> None:
        table = LeaseTable()
        self.assertEqual(table.grant("a", 0, 5).token, 1)
        self.assertEqual(table.grant("b", 0, 5).token, 2)
        self.assertEqual(table.grant("c", 0, 5).token, 3)

    def test_grant_refused_while_live(self) -> None:
        table = LeaseTable()
        table.grant("w1", 0, 10)
        with self.assertRaises(LeaseConflictError):
            table.grant("w1", 9, 10)

    def test_grant_allowed_at_expiry_boundary_and_gets_new_token(self) -> None:
        table = LeaseTable()
        first = table.grant("w1", 0, 10)
        second = table.grant("w1", 10, 10)
        self.assertNotEqual(first.token, second.token)
        self.assertEqual(second.token, 2)
        self.assertEqual(second.expires_at, 20)

    def test_expired_unswept_lease_is_replaced(self) -> None:
        table = LeaseTable()
        table.grant("w1", 0, 1)
        record = table.grant("w1", 100, 1)
        self.assertEqual(record.granted_at, 100)
        self.assertEqual(len(table), 1)

    def test_grant_with_ttl_one_is_valid(self) -> None:
        record = LeaseTable().grant("w1", 0, 1)
        self.assertEqual(record.expires_at, 1)

    def test_grant_at_tick_zero(self) -> None:
        record = LeaseTable().grant("w1", 0, 3)
        self.assertEqual((record.granted_at, record.expires_at), (0, 3))

    def test_large_tick_values_are_exact(self) -> None:
        big = 10**30
        record = LeaseTable().grant("w1", big, 10**20)
        self.assertEqual(record.expires_at, big + 10**20)

    def test_worker_id_must_be_str(self) -> None:
        table = LeaseTable()
        for bad in (None, 1, b"w1", ["w1"], ("w1",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                table.grant(bad, 0, 1)  # type: ignore[arg-type]

    def test_worker_id_str_subclass_rejected(self) -> None:
        class Name(str):
            pass

        with self.assertRaises(TypeError):
            LeaseTable().grant(Name("w1"), 0, 1)

    def test_empty_worker_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("", 0, 1)

    def test_now_must_be_int_not_bool_or_float(self) -> None:
        table = LeaseTable()
        for bad in (True, 1.0, "0", None, [0]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                table.grant("w1", bad, 1)  # type: ignore[arg-type]

    def test_now_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LeaseTable().grant("w1", -1, 1)

    def test_ttl_must_be_int(self) -> None:
        table = LeaseTable()
        for bad in (True, 2.5, "3", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                table.grant("w1", 0, bad)  # type: ignore[arg-type]

    def test_ttl_zero_and_negative_rejected(self) -> None:
        table = LeaseTable()
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                table.grant("w1", 0, bad)

    def test_failed_grant_does_not_consume_token(self) -> None:
        table = LeaseTable()
        table.grant("w1", 0, 10)
        with self.assertRaises(ValueError):
            table.grant("w2", 0, 0)
        self.assertEqual(table.grant("w2", 0, 1).token, 2)


class RenewTests(unittest.TestCase):
    def test_renew_extends_from_now_and_keeps_token(self) -> None:
        table = LeaseTable()
        granted = table.grant("w1", 0, 10)
        renewed = table.renew("w1", granted.token, 5, 10)
        self.assertEqual(renewed.token, granted.token)
        self.assertEqual(renewed.granted_at, 0)
        self.assertEqual(renewed.expires_at, 15)
        self.assertTrue(table.is_current("w1", granted.token, 14))

    def test_renew_with_wrong_token_is_stale(self) -> None:
        table = LeaseTable()
        granted = table.grant("w1", 0, 10)
        with self.assertRaises(StaleLeaseError):
            table.renew("w1", granted.token + 1, 1, 10)

    def test_renew_unknown_worker_is_stale(self) -> None:
        with self.assertRaises(StaleLeaseError):
            LeaseTable().renew("ghost", 1, 0, 1)

    def test_renew_after_expiry_is_stale(self) -> None:
        table = LeaseTable()
        granted = table.grant("w1", 0, 10)
        with self.assertRaises(StaleLeaseError):
            table.renew("w1", granted.token, 10, 10)

    def test_renew_of_superseded_token_is_stale(self) -> None:
        table = LeaseTable()
        old = table.grant("w1", 0, 1)
        new = table.grant("w1", 5, 10)
        with self.assertRaises(StaleLeaseError):
            table.renew("w1", old.token, 6, 10)
        self.assertEqual(table.renew("w1", new.token, 6, 10).expires_at, 16)

    def test_renew_validates_arguments(self) -> None:
        table = LeaseTable()
        granted = table.grant("w1", 0, 10)
        with self.assertRaises(TypeError):
            table.renew("w1", True, 1, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            table.renew("w1", 0, 1, 1)
        with self.assertRaises(TypeError):
            table.renew("w1", granted.token, 1, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            table.renew("w1", granted.token, 1, 0)
        with self.assertRaises(TypeError):
            table.renew(None, granted.token, 1, 1)  # type: ignore[arg-type]


class FencingTests(unittest.TestCase):
    def test_is_current_true_for_live_token(self) -> None:
        table = LeaseTable()
        record = table.grant("w1", 0, 10)
        self.assertTrue(table.is_current("w1", record.token, 9))

    def test_is_current_false_at_expiry_boundary(self) -> None:
        table = LeaseTable()
        record = table.grant("w1", 0, 10)
        self.assertFalse(table.is_current("w1", record.token, 10))

    def test_is_current_false_for_unknown_worker(self) -> None:
        self.assertFalse(LeaseTable().is_current("w1", 1, 0))

    def test_is_current_false_for_old_token_after_regrant(self) -> None:
        table = LeaseTable()
        old = table.grant("w1", 0, 1)
        new = table.grant("w1", 1, 10)
        self.assertFalse(table.is_current("w1", old.token, 2))
        self.assertTrue(table.is_current("w1", new.token, 2))

    def test_is_current_false_for_token_from_other_worker(self) -> None:
        table = LeaseTable()
        a = table.grant("a", 0, 10)
        table.grant("b", 0, 10)
        self.assertFalse(table.is_current("b", a.token, 1))

    def test_require_current_raises_stale_error(self) -> None:
        table = LeaseTable()
        record = table.grant("w1", 0, 10)
        table.require_current("w1", record.token, 1)
        with self.assertRaises(StaleLeaseError):
            table.require_current("w1", record.token + 5, 1)

    def test_stale_error_is_lease_error(self) -> None:
        self.assertTrue(issubclass(StaleLeaseError, LeaseError))
        self.assertTrue(issubclass(LeaseConflictError, LeaseError))

    def test_is_current_validates_token_type(self) -> None:
        table = LeaseTable()
        with self.assertRaises(TypeError):
            table.is_current("w1", "1", 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            table.is_current("w1", 0, 0)


class SweepTests(unittest.TestCase):
    def test_sweep_empty_table(self) -> None:
        self.assertEqual(LeaseTable().sweep(100), ())

    def test_sweep_removes_only_expired(self) -> None:
        table = LeaseTable()
        table.grant("a", 0, 5)
        keep = table.grant("b", 0, 50)
        removed = table.sweep(5)
        self.assertEqual([r.worker_id for r in removed], ["a"])
        self.assertEqual(len(table), 1)
        self.assertTrue(table.is_current("b", keep.token, 5))

    def test_sweep_output_sorted_by_expiry_then_worker(self) -> None:
        table = LeaseTable()
        table.grant("c", 0, 3)
        table.grant("a", 0, 3)
        table.grant("b", 0, 2)
        removed = table.sweep(10)
        self.assertEqual([r.worker_id for r in removed], ["b", "a", "c"])
        self.assertEqual(len(table), 0)

    def test_sweep_does_not_remove_at_tick_before_expiry(self) -> None:
        table = LeaseTable()
        table.grant("a", 0, 5)
        self.assertEqual(table.sweep(4), ())
        self.assertEqual(len(table), 1)

    def test_sweep_then_stale_token_rejected(self) -> None:
        table = LeaseTable()
        record = table.grant("a", 0, 1)
        table.sweep(1)
        with self.assertRaises(StaleLeaseError):
            table.renew("a", record.token, 1, 1)

    def test_sweep_validates_now(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().sweep("1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LeaseTable().sweep(-1)


class ActiveTests(unittest.TestCase):
    def test_active_sorted_by_worker_id_and_excludes_expired(self) -> None:
        table = LeaseTable()
        table.grant("z", 0, 10)
        table.grant("m", 0, 2)
        table.grant("a", 0, 10)
        self.assertEqual([r.worker_id for r in table.active(1)], ["a", "m", "z"])
        self.assertEqual([r.worker_id for r in table.active(2)], ["a", "z"])

    def test_active_empty(self) -> None:
        self.assertEqual(LeaseTable().active(0), ())

    def test_active_does_not_mutate(self) -> None:
        table = LeaseTable()
        table.grant("a", 0, 1)
        table.active(5)
        self.assertEqual(len(table), 1)

    def test_active_validates_now(self) -> None:
        with self.assertRaises(TypeError):
            LeaseTable().active(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LeaseTable().active(-5)


class RecordTests(unittest.TestCase):
    def test_record_is_frozen(self) -> None:
        record = LeaseRecord("w1", 1, 0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.token = 2  # type: ignore[misc]

    def test_record_is_live_boundaries(self) -> None:
        record = LeaseRecord("w1", 1, 0, 5)
        self.assertTrue(record.is_live(0))
        self.assertTrue(record.is_live(4))
        self.assertFalse(record.is_live(5))

    def test_record_rejects_bad_fields(self) -> None:
        with self.assertRaises(TypeError):
            LeaseRecord(1, 1, 0, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LeaseRecord("", 1, 0, 1)
        with self.assertRaises(TypeError):
            LeaseRecord("w1", True, 0, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LeaseRecord("w1", 0, 0, 1)
        with self.assertRaises(ValueError):
            LeaseRecord("w1", 1, -1, 1)
        with self.assertRaises(ValueError):
            LeaseRecord("w1", 1, 5, 5)
        with self.assertRaises(TypeError):
            LeaseRecord("w1", 1, 0, 1.0)  # type: ignore[arg-type]

    def test_is_live_validates_now(self) -> None:
        record = LeaseRecord("w1", 1, 0, 5)
        with self.assertRaises(TypeError):
            record.is_live(1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            record.is_live(-1)


class DeterminismTests(unittest.TestCase):
    def test_same_operations_yield_same_results(self) -> None:
        def run() -> list:
            table = LeaseTable()
            out = [table.grant("b", 0, 4), table.grant("a", 1, 2)]
            out.append(table.renew("b", out[0].token, 3, 4))
            out.extend(table.sweep(4))
            out.extend(table.active(4))
            return out

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
