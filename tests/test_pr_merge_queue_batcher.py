import unittest

from repo_ready.pr_merge_queue_batcher import (
    Delivery,
    MergeQueueError,
    plan_batches,
    render_plan,
)


def _delivery(
    delivery_id: str,
    files: tuple[str, ...],
    *,
    position: int = 0,
    status: str = "green",
    repo: str = "acme/widgets",
    visibility: str = "public",
) -> Delivery:
    return Delivery(
        delivery_id=delivery_id,
        repo=repo,
        visibility=visibility,
        files=files,
        status=status,
        queue_position=position,
    )


def _layout(plan) -> list[tuple[str, ...]]:
    return [batch.delivery_ids for batch in plan.batches]


class TestDeliveryValidation(unittest.TestCase):
    def test_files_are_normalized_sorted_and_deduplicated(self) -> None:
        delivery = _delivery("d1", ("./src\\b.py", "src/a.py", "src//b.py"))
        self.assertEqual(delivery.files, ("src/a.py", "src/b.py"))

    def test_rejects_blank_id(self) -> None:
        with self.assertRaises(MergeQueueError):
            _delivery("  ", ("a.py",))

    def test_rejects_non_string_id(self) -> None:
        with self.assertRaises(MergeQueueError):
            _delivery(7, ("a.py",))  # type: ignore[arg-type]

    def test_rejects_blank_repo(self) -> None:
        with self.assertRaises(MergeQueueError):
            _delivery("d1", ("a.py",), repo="")

    def test_rejects_unknown_visibility(self) -> None:
        with self.assertRaisesRegex(MergeQueueError, "visibility"):
            _delivery("d1", ("a.py",), visibility="internal")

    def test_rejects_unknown_status(self) -> None:
        with self.assertRaisesRegex(MergeQueueError, "status"):
            _delivery("d1", ("a.py",), status="yellow")

    def test_rejects_empty_footprint(self) -> None:
        with self.assertRaisesRegex(MergeQueueError, "at least one file"):
            _delivery("d1", ())

    def test_rejects_string_footprint(self) -> None:
        with self.assertRaisesRegex(MergeQueueError, "sequence"):
            _delivery("d1", "a.py")  # type: ignore[arg-type]

    def test_rejects_non_iterable_footprint(self) -> None:
        with self.assertRaisesRegex(MergeQueueError, "sequence"):
            _delivery("d1", 42)  # type: ignore[arg-type]

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaisesRegex(MergeQueueError, "d1"):
            _delivery("d1", ("/etc/passwd",))

    def test_rejects_escaping_path(self) -> None:
        with self.assertRaises(MergeQueueError):
            _delivery("d1", ("../outside.py",))

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(MergeQueueError):
            _delivery("d1", (3,))  # type: ignore[arg-type]

    def test_rejects_negative_position(self) -> None:
        with self.assertRaisesRegex(MergeQueueError, "queue_position"):
            _delivery("d1", ("a.py",), position=-1)

    def test_rejects_bool_position(self) -> None:
        with self.assertRaises(MergeQueueError):
            _delivery("d1", ("a.py",), position=True)


class TestPlanBatches(unittest.TestCase):
    def test_empty_queue_yields_empty_plan(self) -> None:
        plan = plan_batches([])
        self.assertEqual(plan.batches, ())
        self.assertEqual(plan.held, ())

    def test_disjoint_deliveries_share_one_batch(self) -> None:
        plan = plan_batches(
            [
                _delivery("d1", ("src/a.py",), position=0),
                _delivery("d2", ("src/b.py",), position=1),
                _delivery("d3", ("docs/c.md",), position=2),
            ]
        )
        self.assertEqual(_layout(plan), [("d1", "d2", "d3")])
        self.assertEqual(
            plan.batches[0].footprint, ("docs/c.md", "src/a.py", "src/b.py")
        )

    def test_shared_file_splits_batches(self) -> None:
        plan = plan_batches(
            [
                _delivery("d1", ("src/a.py",), position=0),
                _delivery("d2", ("src/a.py", "src/b.py"), position=1),
            ]
        )
        self.assertEqual(_layout(plan), [("d1",), ("d2",)])

    def test_directory_footprint_conflicts_with_files_beneath_it(self) -> None:
        plan = plan_batches(
            [
                _delivery("d1", ("src/pkg",), position=0),
                _delivery("d2", ("src/pkg/mod.py",), position=1),
                _delivery("d3", ("src/pkg_other.py",), position=2),
            ]
        )
        self.assertEqual(_layout(plan), [("d1", "d3"), ("d2",)])

    def test_first_fit_backfills_earlier_batches(self) -> None:
        plan = plan_batches(
            [
                _delivery("d1", ("a.py",), position=0),
                _delivery("d2", ("a.py",), position=1),
                _delivery("d3", ("b.py",), position=2),
                _delivery("d4", ("a.py", "b.py"), position=3),
            ]
        )
        self.assertEqual(_layout(plan), [("d1", "d3"), ("d2",), ("d4",)])

    def test_deliveries_within_a_batch_are_pairwise_disjoint(self) -> None:
        deliveries = [
            _delivery(f"d{i}", (f"mod{i % 3}.py", f"unique{i}.py"), position=i)
            for i in range(9)
        ]
        plan = plan_batches(deliveries)
        for batch in plan.batches:
            files = [path for d in batch.deliveries for path in d.files]
            self.assertEqual(len(files), len(set(files)))
        planned = sorted(d for batch in plan.batches for d in batch.delivery_ids)
        self.assertEqual(planned, sorted(d.delivery_id for d in deliveries))

    def test_max_batch_size_caps_batches(self) -> None:
        deliveries = [_delivery(f"d{i}", (f"f{i}.py",), position=i) for i in range(5)]
        plan = plan_batches(deliveries, max_batch_size=2)
        self.assertEqual(_layout(plan), [("d0", "d1"), ("d2", "d3"), ("d4",)])

    def test_max_batch_size_one_tests_each_delivery_alone(self) -> None:
        deliveries = [_delivery(f"d{i}", (f"f{i}.py",), position=i) for i in range(3)]
        plan = plan_batches(deliveries, max_batch_size=1)
        self.assertEqual(_layout(plan), [("d0",), ("d1",), ("d2",)])

    def test_invalid_max_batch_size(self) -> None:
        for value in (0, -3, True, 2.5, "4"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(MergeQueueError, "max_batch_size"):
                    plan_batches([], max_batch_size=value)  # type: ignore[arg-type]

    def test_non_green_deliveries_are_held_with_reason(self) -> None:
        plan = plan_batches(
            [
                _delivery("d1", ("a.py",), position=0),
                _delivery("d2", ("b.py",), position=1, status="red"),
                _delivery("d3", ("c.py",), position=2, status="pending"),
            ]
        )
        self.assertEqual(_layout(plan), [("d1",)])
        self.assertEqual(
            [(h.delivery_id, h.reason) for h in plan.held],
            [("d2", "status is red"), ("d3", "status is pending")],
        )

    def test_held_deliveries_do_not_block_footprints(self) -> None:
        plan = plan_batches(
            [
                _delivery("d1", ("a.py",), position=0, status="red"),
                _delivery("d2", ("a.py",), position=1),
                _delivery("d3", ("b.py",), position=2),
            ]
        )
        self.assertEqual(_layout(plan), [("d2", "d3")])

    def test_repos_are_never_mixed(self) -> None:
        plan = plan_batches(
            [
                _delivery("d1", ("a.py",), position=0, repo="acme/core"),
                _delivery(
                    "d2", ("a.py",), position=1, repo="acme/infra", visibility="private"
                ),
                _delivery("d3", ("b.py",), position=2, repo="acme/core"),
            ]
        )
        self.assertEqual(_layout(plan), [("d1", "d3"), ("d2",)])
        self.assertEqual(
            [(b.repo, b.visibility) for b in plan.batches],
            [("acme/core", "public"), ("acme/infra", "private")],
        )

    def test_conflicting_visibility_for_one_repo_is_rejected(self) -> None:
        with self.assertRaisesRegex(MergeQueueError, "both"):
            plan_batches(
                [
                    _delivery("d1", ("a.py",), repo="acme/core"),
                    _delivery("d2", ("b.py",), repo="acme/core", visibility="private"),
                ]
            )

    def test_duplicate_delivery_id_is_rejected(self) -> None:
        with self.assertRaisesRegex(MergeQueueError, "duplicate"):
            plan_batches([_delivery("d1", ("a.py",)), _delivery("d1", ("b.py",))])

    def test_non_delivery_item_is_rejected(self) -> None:
        with self.assertRaisesRegex(MergeQueueError, "Delivery"):
            plan_batches([{"delivery_id": "d1"}])  # type: ignore[list-item]

    def test_plan_is_independent_of_input_order(self) -> None:
        deliveries = [
            _delivery("d1", ("a.py",), position=0),
            _delivery("d2", ("a.py", "b.py"), position=1),
            _delivery("d3", ("c.py",), position=2),
            _delivery("d4", ("b.py",), position=3),
            _delivery("d5", ("z.py",), position=4, status="red"),
        ]
        expected = plan_batches(deliveries)
        self.assertEqual(plan_batches(reversed(deliveries)), expected)
        self.assertEqual(plan_batches(deliveries[2:] + deliveries[:2]), expected)

    def test_equal_positions_tie_break_on_delivery_id(self) -> None:
        plan = plan_batches(
            [
                _delivery("b", ("x.py",), position=5),
                _delivery("a", ("x.py",), position=5),
            ]
        )
        self.assertEqual(_layout(plan), [("a",), ("b",)])

    def test_batch_ids_are_sequential(self) -> None:
        plan = plan_batches(
            [_delivery(f"d{i}", ("same.py",), position=i) for i in range(3)]
        )
        self.assertEqual(
            [b.batch_id for b in plan.batches],
            ["batch-001", "batch-002", "batch-003"],
        )


class TestRenderPlan(unittest.TestCase):
    def test_render_uses_repo_terminology_and_signature(self) -> None:
        plan = plan_batches(
            [
                _delivery("d1", ("a.py",), position=0, repo="acme/core"),
                _delivery(
                    "d2", ("b.py",), position=1, repo="acme/vault", visibility="private"
                ),
                _delivery("d3", ("c.py",), position=2, repo="acme/core", status="red"),
            ]
        )
        text = render_plan(plan)
        self.assertEqual(
            text,
            "\n".join(
                [
                    "# Graded merge-queue plan",
                    "",
                    "2 atomic batch(es), 1 held delivery(ies).",
                    "",
                    "## batch-001 (public repo acme/core)",
                    "- d1: a.py",
                    "",
                    "## batch-002 (private repo acme/vault)",
                    "- d2: b.py",
                    "",
                    "## Held",
                    "- d3: status is red",
                    "",
                    "The Ormas team",
                    "",
                ]
            ),
        )

    def test_render_empty_plan(self) -> None:
        text = render_plan(plan_batches([]))
        self.assertIn("0 atomic batch(es), 0 held delivery(ies).", text)
        self.assertNotIn("## Held", text)
        self.assertTrue(text.endswith("The Ormas team\n"))


if __name__ == "__main__":
    unittest.main()
