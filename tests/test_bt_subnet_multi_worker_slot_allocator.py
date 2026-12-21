import unittest

from repo_ready.bt_subnet_multi_worker_slot_allocator import (
    PRIVATE_REPO,
    PUBLIC_REPO,
    REASON_IDENTITY_CAP,
    REASON_ORG_CAP,
    REASON_WORKER_CAPACITY,
    SlotAllocationError,
    SlotAssignment,
    SlotRequest,
    WorkerSpec,
    allocate_slots,
    format_plan,
)


def _workers(**capacities: int) -> list[WorkerSpec]:
    return [WorkerSpec(worker_id, cap) for worker_id, cap in capacities.items()]


class TestAllocateSlots(unittest.TestCase):
    def test_spreads_requests_across_workers(self) -> None:
        plan = allocate_slots(
            _workers(w1=2, w2=2),
            [SlotRequest("j1", "org-a"), SlotRequest("j2", "org-a"), SlotRequest("j3", "org-b")],
            identity_cap=10,
            org_caps={"org-a": 5, "org-b": 5},
        )
        self.assertEqual(
            [(a.job_id, a.worker_id) for a in plan.assignments],
            [("j1", "w1"), ("j2", "w2"), ("j3", "w1")],
        )
        self.assertEqual(plan.deferred, ())
        self.assertEqual(plan.worker_usage, {"w1": 2, "w2": 1})
        self.assertEqual(plan.org_usage, {"org-a": 2, "org-b": 1})
        self.assertEqual(plan.identity_usage, 3)

    def test_org_cap_is_never_exceeded(self) -> None:
        plan = allocate_slots(
            _workers(w1=5),
            [SlotRequest(f"j{i}", "org-a") for i in range(4)] + [SlotRequest("k", "org-b")],
            identity_cap=10,
            org_caps={"org-a": 2, "org-b": 1},
        )
        self.assertEqual(plan.org_usage, {"org-a": 2, "org-b": 1})
        self.assertEqual(
            [(d.request.job_id, d.reason) for d in plan.deferred],
            [("j2", REASON_ORG_CAP), ("j3", REASON_ORG_CAP)],
        )

    def test_identity_cap_blocks_before_org_cap(self) -> None:
        plan = allocate_slots(
            _workers(w1=5, w2=5),
            [SlotRequest("j1", "org-a"), SlotRequest("j2", "org-a"), SlotRequest("j3", "org-b")],
            identity_cap=1,
            org_caps={"org-a": 1, "org-b": 1},
        )
        self.assertEqual([a.job_id for a in plan.assignments], ["j1"])
        self.assertEqual(
            [d.reason for d in plan.deferred], [REASON_IDENTITY_CAP, REASON_IDENTITY_CAP]
        )

    def test_worker_capacity_exhausted(self) -> None:
        plan = allocate_slots(
            _workers(w1=1, w2=0),
            [SlotRequest("j1", "org-a"), SlotRequest("j2", "org-b")],
            identity_cap=10,
            org_caps={},
            default_org_cap=3,
        )
        self.assertEqual([a.worker_id for a in plan.assignments], ["w1"])
        self.assertEqual(plan.deferred[0].reason, REASON_WORKER_CAPACITY)

    def test_service_order_priority_then_graded_then_job_id(self) -> None:
        plan = allocate_slots(
            _workers(w1=3),
            [
                SlotRequest("a", "org", priority=0),
                SlotRequest("b", "org", priority=0, graded=True),
                SlotRequest("c", "org", priority=5, visibility=PRIVATE_REPO),
                SlotRequest("d", "org", priority=0, graded=True),
            ],
            identity_cap=3,
            org_caps={"org": 3},
        )
        self.assertEqual([a.job_id for a in plan.assignments], ["c", "b", "d"])
        self.assertEqual([d.request.job_id for d in plan.deferred], ["a"])

    def test_active_assignments_consume_slots(self) -> None:
        plan = allocate_slots(
            _workers(w1=2, w2=2),
            [SlotRequest("new1", "org-a"), SlotRequest("new2", "org-a")],
            identity_cap=4,
            org_caps={"org-a": 2},
            active=[SlotAssignment("old", "org-a", "w1")],
        )
        self.assertEqual([(a.job_id, a.worker_id) for a in plan.assignments], [("new1", "w2")])
        self.assertEqual(plan.deferred[0].reason, REASON_ORG_CAP)
        self.assertEqual(plan.worker_usage, {"w1": 1, "w2": 1})
        self.assertEqual(plan.identity_usage, 2)

    def test_deterministic_regardless_of_input_order(self) -> None:
        requests = [SlotRequest(f"j{i}", f"org-{i % 3}", priority=i % 2) for i in range(9)]
        kwargs = {"identity_cap": 6, "org_caps": {}, "default_org_cap": 2}
        first = allocate_slots(_workers(w1=3, w2=3), requests, **kwargs)
        second = allocate_slots(
            list(reversed(_workers(w1=3, w2=3))), list(reversed(requests)), **kwargs
        )
        self.assertEqual(first, second)

    def test_no_requests(self) -> None:
        plan = allocate_slots(_workers(w1=1), [], identity_cap=0, org_caps={})
        self.assertEqual((plan.assignments, plan.deferred, plan.identity_usage), ((), (), 0))


class TestInvalidInput(unittest.TestCase):
    def test_worker_validation(self) -> None:
        for worker_id, capacity in [("", 1), ("  ", 1), ("w", -1), ("w", True), ("w", 1.5)]:
            with self.subTest(worker_id=worker_id, capacity=capacity):
                with self.assertRaises(SlotAllocationError):
                    WorkerSpec(worker_id, capacity)  # type: ignore[arg-type]

    def test_request_validation(self) -> None:
        cases = [
            {"job_id": "", "org": "o"},
            {"job_id": "j", "org": ""},
            {"job_id": "j", "org": "o", "visibility": "internal"},
            {"job_id": "j", "org": "o", "priority": "1"},
            {"job_id": "j", "org": "o", "priority": False},
            {"job_id": "j", "org": "o", "graded": 1},
        ]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(SlotAllocationError):
                    SlotRequest(**case)  # type: ignore[arg-type]

    def test_invalid_caps(self) -> None:
        workers = _workers(w1=1)
        for kwargs in [
            {"identity_cap": -1, "org_caps": {}},
            {"identity_cap": True, "org_caps": {}},
            {"identity_cap": 1, "org_caps": {"o": -2}},
            {"identity_cap": 1, "org_caps": {"": 1}},
            {"identity_cap": 1, "org_caps": {}, "default_org_cap": -1},
        ]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(SlotAllocationError):
                    allocate_slots(workers, [], **kwargs)  # type: ignore[arg-type]

    def test_unknown_org_without_default(self) -> None:
        with self.assertRaisesRegex(SlotAllocationError, "no concurrency cap"):
            allocate_slots(
                _workers(w1=1), [SlotRequest("j", "mystery")], identity_cap=1, org_caps={}
            )

    def test_duplicates(self) -> None:
        with self.assertRaisesRegex(SlotAllocationError, "duplicate worker_id"):
            allocate_slots(_workers(w1=1) * 2, [], identity_cap=1, org_caps={})
        with self.assertRaisesRegex(SlotAllocationError, "duplicate job_id"):
            allocate_slots(
                _workers(w1=1),
                [SlotRequest("j", "o"), SlotRequest("j", "o")],
                identity_cap=1,
                org_caps={"o": 1},
            )
        with self.assertRaisesRegex(SlotAllocationError, "duplicate job_id"):
            allocate_slots(
                _workers(w1=2),
                [SlotRequest("j", "o")],
                identity_cap=2,
                org_caps={"o": 2},
                active=[SlotAssignment("j", "o", "w1")],
            )

    def test_wrong_types(self) -> None:
        with self.assertRaises(SlotAllocationError):
            allocate_slots([("w1", 1)], [], identity_cap=1, org_caps={})  # type: ignore[list-item]
        with self.assertRaises(SlotAllocationError):
            allocate_slots(
                _workers(w1=1), [("j", "o")], identity_cap=1, org_caps={}  # type: ignore[list-item]
            )
        with self.assertRaises(SlotAllocationError):
            allocate_slots(
                _workers(w1=1), [], identity_cap=1, org_caps={}, active=[("j", "o", "w1")]  # type: ignore[list-item]
            )

    def test_invalid_active_assignments(self) -> None:
        cases = [
            ({"identity_cap": 5, "org_caps": {"o": 5}}, [SlotAssignment("a", "o", "ghost")]),
            (
                {"identity_cap": 5, "org_caps": {"o": 5}},
                [SlotAssignment("a", "o", "w1"), SlotAssignment("b", "o", "w1")],
            ),
            (
                {"identity_cap": 5, "org_caps": {"o": 1}},
                [SlotAssignment("a", "o", "w1"), SlotAssignment("b", "o", "w2")],
            ),
            (
                {"identity_cap": 1, "org_caps": {"o": 5}},
                [SlotAssignment("a", "o", "w1"), SlotAssignment("b", "o", "w2")],
            ),
            ({"identity_cap": 5, "org_caps": {}}, [SlotAssignment("a", "o", "w1")]),
        ]
        for kwargs, active in cases:
            with self.subTest(kwargs=kwargs, active=active):
                with self.assertRaises(SlotAllocationError):
                    allocate_slots(_workers(w1=1, w2=1), [], active=active, **kwargs)  # type: ignore[arg-type]

    def test_assignment_validation(self) -> None:
        with self.assertRaises(SlotAllocationError):
            SlotAssignment("j", "o", "")


class TestFormatPlan(unittest.TestCase):
    def test_summary_uses_terminology_and_signature(self) -> None:
        plan = allocate_slots(
            _workers(w1=1),
            [
                SlotRequest("j1", "org-a", visibility=PUBLIC_REPO),
                SlotRequest("j2", "org-b", visibility=PRIVATE_REPO, graded=True),
            ],
            identity_cap=1,
            org_caps={},
            default_org_cap=1,
        )
        self.assertEqual(
            format_plan(plan),
            "\n".join(
                [
                    "Slot allocation: 1/1 identity slots in use",
                    "Placed 1 job(s), deferred 1.",
                    "  placed j2 (org-b) on w1",
                    "  deferred public repo job j1 (org-a): identity_cap",
                    "-- The Ormas team",
                ]
            ),
        )

    def test_graded_label_on_deferred(self) -> None:
        plan = allocate_slots(
            _workers(w1=0),
            [SlotRequest("j", "o", visibility=PRIVATE_REPO, graded=True)],
            identity_cap=1,
            org_caps={"o": 1},
        )
        self.assertIn("deferred Graded private repo job j (o): worker_capacity", format_plan(plan))


if __name__ == "__main__":
    unittest.main()
