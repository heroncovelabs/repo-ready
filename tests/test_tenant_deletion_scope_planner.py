import unittest

from repo_ready.tenant_deletion_scope_planner import (
    PHASES,
    DeletionScopePlan,
    DeletionTarget,
    plan_tenant_deletion,
    render_plan_markdown,
)

TABLES = [
    {"name": "orders", "tenant_column": "tenant_id", "depends_on": ["customers"]},
    {"name": "order_items", "tenant_column": "tenant_id", "depends_on": ["orders"]},
    {"name": "customers", "tenant_column": "tenant_id"},
    {"name": "currencies"},
]
CACHES = [
    {"name": "session-cache", "key_pattern": "sess:{tenant_id}:*"},
    {"name": "catalog-cache", "key_pattern": "cat:{tenant_id}:*"},
]
BRANCHES = ["main", "tenant/acme/import", "tenant/acme2/import", "tenant/acme/backfill"]
BUCKETS = [
    {"bucket": "uploads", "prefix": "tenants/{tenant_id}"},
    {"bucket": "exports", "prefix": "/{tenant_id}/"},
]


def full_plan(**overrides):
    kwargs = {
        "tables": TABLES,
        "caches": CACHES,
        "branches": BRANCHES,
        "buckets": BUCKETS,
    }
    kwargs.update(overrides)
    return plan_tenant_deletion("acme", **kwargs)


def resources(plan, store):
    return [t.resource for t in plan.targets_for(store)]


class TestPlanContents(unittest.TestCase):
    def test_tables_are_ordered_children_first(self) -> None:
        plan = full_plan()
        self.assertEqual(
            resources(plan, "primary_db"), ["order_items", "orders", "customers"]
        )
        self.assertEqual(
            plan.targets_for("primary_db")[0],
            DeletionTarget(
                "primary_db", "order_items", "delete_rows", "tenant_id = 'acme'"
            ),
        )

    def test_shared_tables_are_skipped(self) -> None:
        self.assertEqual(full_plan().skipped_tables, ("currencies",))

    def test_cache_patterns_are_filled_and_sorted(self) -> None:
        targets = full_plan().targets_for("read_cache")
        self.assertEqual(
            [(t.resource, t.action, t.selector) for t in targets],
            [
                ("catalog-cache", "evict_keys", "cat:acme:*"),
                ("session-cache", "evict_keys", "sess:acme:*"),
            ],
        )

    def test_branches_match_only_the_tenant_prefix(self) -> None:
        plan = full_plan()
        self.assertEqual(
            resources(plan, "staging_branch"),
            ["tenant/acme/backfill", "tenant/acme/import"],
        )

    def test_custom_branch_prefix(self) -> None:
        plan = full_plan(
            branches=["staging-acme-x", "staging-other"],
            branch_prefix="staging-{tenant_id}-",
        )
        self.assertEqual(resources(plan, "staging_branch"), ["staging-acme-x"])

    def test_duplicate_branches_collapse(self) -> None:
        plan = full_plan(branches=["tenant/acme/a", " tenant/acme/a "])
        self.assertEqual(resources(plan, "staging_branch"), ["tenant/acme/a"])

    def test_bucket_prefixes_end_with_slash(self) -> None:
        targets = full_plan().targets_for("object_store")
        self.assertEqual(
            [(t.resource, t.selector) for t in targets],
            [("exports", "acme/"), ("uploads", "tenants/acme/")],
        )

    def test_phase_order(self) -> None:
        stores = [t.store for t in full_plan().targets]
        self.assertEqual(stores, sorted(stores, key=PHASES.index))

    def test_empty_inventory(self) -> None:
        plan = plan_tenant_deletion("acme")
        self.assertEqual(plan, DeletionScopePlan("acme", (), ()))

    def test_deterministic_regardless_of_input_order(self) -> None:
        reversed_plan = full_plan(
            tables=list(reversed(TABLES)),
            caches=list(reversed(CACHES)),
            branches=list(reversed(BRANCHES)),
            buckets=list(reversed(BUCKETS)),
        )
        self.assertEqual(full_plan(), reversed_plan)

    def test_accepts_generators(self) -> None:
        plan = full_plan(tables=(t for t in TABLES), branches=iter(BRANCHES))
        self.assertEqual(plan, full_plan())

    def test_depends_on_accepts_iterator(self) -> None:
        tables = [
            {"name": "accounts", "tenant_column": "tenant_id"},
            {"name": "invoices", "tenant_column": "tenant_id", "depends_on": iter(["accounts"])},
        ]
        plan = plan_tenant_deletion("acme", tables=tables)
        self.assertEqual(resources(plan, "primary_db"), ["invoices", "accounts"])

    def test_to_dict(self) -> None:
        data = full_plan().to_dict()
        self.assertEqual(data["tenant_id"], "acme")
        self.assertEqual(
            data["counts"],
            {"staging_branch": 2, "primary_db": 3, "read_cache": 2, "object_store": 2},
        )
        self.assertEqual(data["skipped_tables"], ["currencies"])
        self.assertEqual(
            data["targets"][0],
            {
                "store": "staging_branch",
                "resource": "tenant/acme/backfill",
                "action": "delete_branch",
                "selector": "tenant/acme/",
            },
        )

    def test_targets_for_unknown_store(self) -> None:
        with self.assertRaises(ValueError):
            full_plan().targets_for("tape_archive")


class TestRenderMarkdown(unittest.TestCase):
    def test_render_lists_every_store_and_signature(self) -> None:
        text = render_plan_markdown(full_plan())
        for store in PHASES:
            self.assertIn(f"## {store}", text)
        self.assertIn("- [ ] delete_rows `order_items` where `tenant_id = 'acme'`", text)
        self.assertIn("- `currencies`", text)
        self.assertTrue(text.endswith("-- The Ormas team\n"))

    def test_render_empty_plan(self) -> None:
        text = render_plan_markdown(plan_tenant_deletion("acme"))
        self.assertEqual(text.count("- nothing in scope"), len(PHASES))
        self.assertNotIn("shared tables", text)


class TestInvalidInput(unittest.TestCase):
    def test_tenant_id_type(self) -> None:
        with self.assertRaises(TypeError):
            plan_tenant_deletion(42)  # type: ignore[arg-type]

    def test_tenant_id_values(self) -> None:
        for bad in ["", " acme", "*", "acme/../x", "-acme", "a" * 65, "acme%"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                plan_tenant_deletion(bad)

    def test_inventory_must_be_iterable_of_items(self) -> None:
        for kwargs in [{"tables": "orders"}, {"caches": 3}, {"buckets": {"bucket": "b"}}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                plan_tenant_deletion("acme", **kwargs)

    def test_entries_must_be_mappings(self) -> None:
        with self.assertRaises(TypeError):
            plan_tenant_deletion("acme", tables=["orders"])

    def test_missing_or_blank_name(self) -> None:
        with self.assertRaises(TypeError):
            plan_tenant_deletion("acme", tables=[{"tenant_column": "tenant_id"}])
        with self.assertRaises(ValueError):
            plan_tenant_deletion("acme", caches=[{"name": " ", "key_pattern": "{tenant_id}"}])

    def test_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            plan_tenant_deletion("acme", tables=[{"name": "a"}, {"name": "a"}])
        with self.assertRaises(ValueError):
            plan_tenant_deletion("acme", caches=CACHES + CACHES[:1])
        with self.assertRaises(ValueError):
            plan_tenant_deletion(
                "acme",
                buckets=[
                    {"bucket": "b", "prefix": "{tenant_id}"},
                    {"bucket": "b", "prefix": "{tenant_id}/"},
                ],
            )

    def test_invalid_tenant_column(self) -> None:
        with self.assertRaises(ValueError):
            plan_tenant_deletion(
                "acme", tables=[{"name": "a", "tenant_column": "id; drop table a"}]
            )

    def test_bad_depends_on(self) -> None:
        with self.assertRaises(TypeError):
            plan_tenant_deletion("acme", tables=[{"name": "a", "depends_on": "b"}])
        with self.assertRaises(TypeError):
            plan_tenant_deletion("acme", tables=[{"name": "a", "depends_on": [1]}])

    def test_unknown_dependency(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown tables"):
            plan_tenant_deletion("acme", tables=[{"name": "a", "depends_on": ["b"]}])

    def test_self_dependency(self) -> None:
        with self.assertRaisesRegex(ValueError, "itself"):
            plan_tenant_deletion("acme", tables=[{"name": "a", "depends_on": ["a"]}])

    def test_dependency_cycle(self) -> None:
        tables = [
            {"name": "a", "depends_on": ["b"]},
            {"name": "b", "depends_on": ["c"]},
            {"name": "c", "depends_on": ["a"]},
            {"name": "d", "depends_on": ["a"]},
        ]
        with self.assertRaisesRegex(ValueError, r"cycle among \['a', 'b', 'c'\]"):
            plan_tenant_deletion("acme", tables=tables)

    def test_patterns_need_placeholder(self) -> None:
        with self.assertRaises(ValueError):
            plan_tenant_deletion("acme", caches=[{"name": "c", "key_pattern": "*"}])
        with self.assertRaises(ValueError):
            plan_tenant_deletion("acme", buckets=[{"bucket": "b", "prefix": "tenants/"}])
        with self.assertRaises(ValueError):
            plan_tenant_deletion("acme", branch_prefix="tenant/")

    def test_branch_prefix_type(self) -> None:
        with self.assertRaises(TypeError):
            plan_tenant_deletion("acme", branch_prefix=None)  # type: ignore[arg-type]

    def test_bad_branch_names(self) -> None:
        with self.assertRaises(TypeError):
            plan_tenant_deletion("acme", branches=[None])
        with self.assertRaises(ValueError):
            plan_tenant_deletion("acme", branches=["  "])


if __name__ == "__main__":
    unittest.main()
