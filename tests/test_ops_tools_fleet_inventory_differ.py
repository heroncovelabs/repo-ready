import unittest

from repo_ready.ops_tools_fleet_inventory_differ import (
    CREATE,
    REMOVE,
    UPDATE,
    AttributeChange,
    ReconcileAction,
    diff_inventories,
    render_actions,
    summarize_actions,
)

DESIRED = {
    "web-02": {"role": "web", "os": "debian-12", "cpus": 4},
    "web-01": {"role": "web", "os": "debian-12", "cpus": 4},
    "ci-01": {"role": "runner", "source": "public repo", "tier": "Graded"},
    "db-01": {"role": "db", "source": "private repo"},
}

OBSERVED = {
    "web-01": {"role": "web", "os": "debian-11", "cpus": 4},
    "web-02": {"role": "web", "os": "debian-12", "cpus": 4},
    "db-01": {"role": "db", "legacy": True},
    "old-01": {"role": "batch"},
}


class TestDiffInventories(unittest.TestCase):
    def test_full_plan_is_ordered_by_kind_then_host(self) -> None:
        actions = diff_inventories(DESIRED, OBSERVED)
        self.assertEqual(
            [(a.kind, a.host) for a in actions],
            [
                (CREATE, "ci-01"),
                (UPDATE, "db-01"),
                (UPDATE, "web-01"),
                (REMOVE, "old-01"),
            ],
        )

    def test_create_carries_sorted_desired_attributes(self) -> None:
        create = diff_inventories(DESIRED, OBSERVED)[0]
        self.assertEqual(
            create,
            ReconcileAction(
                "ci-01",
                CREATE,
                attributes=(
                    ("role", "runner"),
                    ("source", "public repo"),
                    ("tier", "Graded"),
                ),
            ),
        )

    def test_update_lists_set_unset_and_changed_attributes(self) -> None:
        actions = {a.host: a for a in diff_inventories(DESIRED, OBSERVED)}
        self.assertEqual(
            actions["db-01"].changes,
            (
                AttributeChange("legacy", None, True, present_desired=False),
                AttributeChange("source", "private repo", None, present_observed=False),
            ),
        )
        self.assertEqual(
            actions["web-01"].changes,
            (AttributeChange("os", "debian-12", "debian-11"),),
        )
        self.assertEqual(actions["web-01"].attributes, ())

    def test_remove_carries_observed_attributes(self) -> None:
        remove = diff_inventories(DESIRED, OBSERVED)[-1]
        self.assertEqual(remove.attributes, (("role", "batch"),))

    def test_prune_false_skips_removals(self) -> None:
        actions = diff_inventories(DESIRED, OBSERVED, prune=False)
        self.assertNotIn(REMOVE, {a.kind for a in actions})
        self.assertEqual(len(actions), 3)

    def test_matching_inventories_yield_no_actions(self) -> None:
        self.assertEqual(diff_inventories(DESIRED, dict(DESIRED)), [])
        self.assertEqual(diff_inventories({}, {}), [])

    def test_none_values_are_distinguished_from_absence(self) -> None:
        actions = diff_inventories({"h": {"a": None}}, {"h": {}})
        self.assertEqual(
            actions[0].changes,
            (AttributeChange("a", None, None, present_observed=False),),
        )
        self.assertEqual(diff_inventories({"h": {"a": None}}, {"h": {"a": None}}), [])

    def test_values_compare_by_type(self) -> None:
        for observed in (True, 1.0, "1"):
            with self.subTest(observed=observed):
                actions = diff_inventories({"h": {"n": 1}}, {"h": {"n": observed}})
                self.assertEqual(actions[0].changes[0].observed, observed)

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        reversed_desired = dict(reversed(list(DESIRED.items())))
        reversed_observed = {
            host: dict(reversed(list(attrs.items())))
            for host, attrs in reversed(list(OBSERVED.items()))
        }
        self.assertEqual(
            diff_inventories(DESIRED, OBSERVED),
            diff_inventories(reversed_desired, reversed_observed),
        )

    def test_inputs_are_not_mutated(self) -> None:
        desired = {"h": {"a": 1}}
        observed = {"h": {"a": 2}, "x": {}}
        diff_inventories(desired, observed)
        self.assertEqual(desired, {"h": {"a": 1}})
        self.assertEqual(observed, {"h": {"a": 2}, "x": {}})


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_inventory(self) -> None:
        with self.assertRaises(TypeError):
            diff_inventories([], {})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_inventories({}, None)  # type: ignore[arg-type]

    def test_non_mapping_host_entry(self) -> None:
        with self.assertRaises(TypeError):
            diff_inventories({"h": ["role"]}, {})  # type: ignore[dict-item]

    def test_bad_host_identifiers(self) -> None:
        with self.assertRaises(TypeError):
            diff_inventories({1: {}}, {})  # type: ignore[dict-item]
        for host in ("", " web-01", "web-01\n"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                diff_inventories({}, {host: {}})

    def test_bad_attribute_names(self) -> None:
        with self.assertRaises(TypeError):
            diff_inventories({"h": {2: "x"}}, {})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            diff_inventories({"h": {" ": "x"}}, {})

    def test_unsupported_attribute_values(self) -> None:
        for value in ([1], {"a": 1}, (1,), object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                diff_inventories({"h": {"a": value}}, {})  # type: ignore[dict-item]

    def test_non_finite_floats_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                diff_inventories({}, {"h": {"a": value}})

    def test_prune_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            diff_inventories({}, {}, prune="yes")  # type: ignore[arg-type]

    def test_unknown_action_kind(self) -> None:
        with self.assertRaises(ValueError):
            ReconcileAction("h", "restart")  # type: ignore[arg-type]

    def test_summarize_rejects_foreign_items(self) -> None:
        with self.assertRaises(TypeError):
            summarize_actions(["create"])  # type: ignore[list-item]


class TestReporting(unittest.TestCase):
    def test_summary_counts(self) -> None:
        self.assertEqual(
            summarize_actions(diff_inventories(DESIRED, OBSERVED)),
            {"create": 1, "update": 2, "remove": 1, "total": 4},
        )
        self.assertEqual(
            summarize_actions([]),
            {"create": 0, "update": 0, "remove": 0, "total": 0},
        )

    def test_render_plan(self) -> None:
        self.assertEqual(
            render_actions(diff_inventories(DESIRED, OBSERVED)),
            "create ci-01\n"
            "  role = 'runner'\n"
            "  source = 'public repo'\n"
            "  tier = 'Graded'\n"
            "update db-01\n"
            "  legacy: unset (was True)\n"
            "  source: set 'private repo'\n"
            "update web-01\n"
            "  os: 'debian-11' -> 'debian-12'\n"
            "remove old-01\n"
            "  role = 'batch'\n"
            "summary: create=1, update=2, remove=1, total=4\n",
        )

    def test_render_empty_plan(self) -> None:
        self.assertEqual(render_actions([]), "no reconcile actions\n")


if __name__ == "__main__":
    unittest.main()
