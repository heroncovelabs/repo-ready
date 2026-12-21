import unittest

from repo_ready.envelope_key_rotation_plan import (
    COMPLETE,
    IN_PROGRESS,
    SIGNATURE,
    RewrapBatch,
    TenantKeyring,
    format_summary,
    plan_rotation,
)

PUBLIC = "public-repo-tenant"
PRIVATE = "private-repo-tenant"


def _rings() -> list[TenantKeyring]:
    return [
        TenantKeyring(PUBLIC, 3, {3: 40, 2: 25, 1: 0}),
        TenantKeyring(PRIVATE, 2, {1: 10, 2: 90}),
    ]


class TestTenantKeyring(unittest.TestCase):
    def test_counts_are_sorted_and_read_only(self) -> None:
        ring = TenantKeyring(PUBLIC, 3, {3: 4, 1: 2, 2: 0})
        self.assertEqual(list(ring.wrapped_counts), [1, 2, 3])
        self.assertEqual(ring.total_keys, 6)
        self.assertEqual(ring.pending, ((1, 2),))
        with self.assertRaises(TypeError):
            ring.wrapped_counts[1] = 0  # type: ignore[index]

    def test_input_mapping_is_copied(self) -> None:
        counts = {1: 5, 2: 0}
        ring = TenantKeyring(PUBLIC, 2, counts)
        counts[1] = 99
        self.assertEqual(ring.wrapped_counts[1], 5)

    def test_invalid_tenant(self) -> None:
        for tenant in ("", "   ", None):
            with self.assertRaises(ValueError):
                TenantKeyring(tenant, 1, {1: 0})  # type: ignore[arg-type]

    def test_invalid_active_version(self) -> None:
        with self.assertRaises(TypeError):
            TenantKeyring(PUBLIC, True, {1: 0})
        with self.assertRaises(TypeError):
            TenantKeyring(PUBLIC, 1.0, {1: 0})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TenantKeyring(PUBLIC, 0, {0: 0})

    def test_active_version_must_exist_and_be_newest(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing"):
            TenantKeyring(PUBLIC, 2, {1: 3})
        with self.assertRaisesRegex(ValueError, "older"):
            TenantKeyring(PUBLIC, 1, {1: 3, 2: 0})

    def test_invalid_counts(self) -> None:
        with self.assertRaises(TypeError):
            TenantKeyring(PUBLIC, 1, [(1, 0)])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TenantKeyring(PUBLIC, 1, {1: -1})
        with self.assertRaises(TypeError):
            TenantKeyring(PUBLIC, 1, {1: 2.5})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            TenantKeyring(PUBLIC, 2, {"1": 0, 2: 0})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TenantKeyring(PUBLIC, 2, {-1: 0, 2: 0})


class TestPlanRotation(unittest.TestCase):
    def test_batches_are_split_and_ordered(self) -> None:
        plan = plan_rotation(_rings(), batch_size=10)
        self.assertEqual(
            plan.batches,
            (
                RewrapBatch(1, PRIVATE, 1, 2, 10),
                RewrapBatch(2, PUBLIC, 2, 3, 10),
                RewrapBatch(3, PUBLIC, 2, 3, 10),
                RewrapBatch(4, PUBLIC, 2, 3, 5),
            ),
        )
        self.assertEqual(plan.pending_keys, 35)
        self.assertEqual(plan.scheduled_keys, 35)
        self.assertEqual(plan.deferred_keys, 0)

    def test_tenant_progress_and_retirement(self) -> None:
        plan = plan_rotation(_rings(), batch_size=10)
        private, public = plan.tenants
        self.assertEqual(private.tenant, PRIVATE)
        self.assertEqual(private.progress_percent, 90.0)
        self.assertEqual(private.retire_ready, ())
        self.assertEqual(private.retire_after_plan, (1,))
        self.assertEqual(private.retire_blocked, ())
        self.assertEqual(public.total_keys, 65)
        self.assertEqual(public.rewrapped_keys, 40)
        self.assertEqual(public.pending_keys, 25)
        self.assertEqual(public.progress_percent, 61.54)
        self.assertEqual(public.retire_ready, (1,))
        self.assertEqual(public.retire_after_plan, (2,))
        self.assertEqual(public.state, IN_PROGRESS)

    def test_max_batches_defers_remaining_keys(self) -> None:
        plan = plan_rotation(_rings(), batch_size=10, max_batches=2)
        self.assertEqual([b.index for b in plan.batches], [1, 2])
        self.assertEqual(plan.scheduled_keys, 20)
        self.assertEqual(plan.deferred_keys, 15)
        private, public = plan.tenants
        self.assertEqual(private.retire_after_plan, (1,))
        self.assertEqual(public.scheduled_keys, 10)
        self.assertEqual(public.retire_after_plan, ())
        self.assertEqual(public.retire_blocked, (2,))

    def test_zero_max_batches_blocks_everything(self) -> None:
        plan = plan_rotation(_rings(), batch_size=10, max_batches=0)
        self.assertEqual(plan.batches, ())
        self.assertEqual(plan.deferred_keys, 35)
        self.assertEqual([t.retire_blocked for t in plan.tenants], [(1,), (2,)])

    def test_completed_tenant(self) -> None:
        plan = plan_rotation([TenantKeyring(PUBLIC, 2, {1: 0, 2: 7})], batch_size=5)
        (status,) = plan.tenants
        self.assertEqual(plan.batches, ())
        self.assertEqual(status.state, COMPLETE)
        self.assertEqual(status.progress_percent, 100.0)
        self.assertEqual(status.retire_ready, (1,))

    def test_empty_keyring_counts_as_complete(self) -> None:
        plan = plan_rotation([TenantKeyring(PUBLIC, 1, {1: 0})], batch_size=1)
        self.assertEqual(plan.tenants[0].progress_percent, 100.0)
        self.assertEqual(plan.tenants[0].state, COMPLETE)

    def test_no_keyrings(self) -> None:
        plan = plan_rotation([], batch_size=3)
        self.assertEqual((plan.batches, plan.tenants, plan.pending_keys), ((), (), 0))

    def test_deterministic_regardless_of_input_order(self) -> None:
        first = plan_rotation(_rings(), batch_size=7).to_dict()
        second = plan_rotation(reversed(_rings()), batch_size=7).to_dict()
        self.assertEqual(first, second)

    def test_to_dict(self) -> None:
        data = plan_rotation([TenantKeyring(PRIVATE, 2, {1: 3, 2: 1})], batch_size=5).to_dict()
        self.assertEqual(
            data,
            {
                "batch_size": 5,
                "max_batches": None,
                "pending_keys": 3,
                "scheduled_keys": 3,
                "deferred_keys": 0,
                "batches": [{"index": 1, "tenant": PRIVATE, "from_version": 1, "to_version": 2, "count": 3}],
                "tenants": [
                    {
                        "tenant": PRIVATE,
                        "active_version": 2,
                        "state": IN_PROGRESS,
                        "total_keys": 4,
                        "rewrapped_keys": 1,
                        "pending_keys": 3,
                        "scheduled_keys": 3,
                        "progress_percent": 25.0,
                        "retire_ready": [],
                        "retire_after_plan": [1],
                        "retire_blocked": [],
                    }
                ],
            },
        )

    def test_invalid_batch_settings(self) -> None:
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                plan_rotation(_rings(), batch_size=bad)
        for bad_type in (True, 2.0, "5"):
            with self.assertRaises(TypeError):
                plan_rotation(_rings(), batch_size=bad_type)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            plan_rotation(_rings(), batch_size=1, max_batches=-1)
        with self.assertRaises(TypeError):
            plan_rotation(_rings(), batch_size=1, max_batches=False)

    def test_invalid_keyrings(self) -> None:
        with self.assertRaises(TypeError):
            plan_rotation([{"tenant": PUBLIC}], batch_size=1)  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plan_rotation([TenantKeyring(PUBLIC, 1, {1: 0}), TenantKeyring(PUBLIC, 1, {1: 2})], batch_size=1)


class TestFormatSummary(unittest.TestCase):
    def test_summary_text(self) -> None:
        text = format_summary(plan_rotation(_rings(), batch_size=10, max_batches=2))
        self.assertEqual(
            text.splitlines(),
            [
                "Envelope key rotation plan",
                "Batches: 2 (batch size 10)",
                "Data keys: 35 pending, 20 scheduled, 15 deferred",
                f"- {PRIVATE} (active v2): in-progress, 90% re-wrapped; retire now: none; "
                "after plan: v1; blocked: none",
                f"- {PUBLIC} (active v3): in-progress, 61.54% re-wrapped; retire now: v1; "
                "after plan: none; blocked: v2",
                f"-- {SIGNATURE}",
            ],
        )
        self.assertEqual(SIGNATURE, "The Ormas team")

    def test_summary_rejects_other_types(self) -> None:
        with self.assertRaises(TypeError):
            format_summary({})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
