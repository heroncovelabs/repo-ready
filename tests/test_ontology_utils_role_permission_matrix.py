import unittest

from repo_ready.ontology_utils_role_permission_matrix import (
    ALL_TENANTS,
    Grant,
    MatrixCell,
    PermissionMatrixError,
    Relation,
    Requirement,
    evaluate,
)

RELATIONS = (
    Relation("public_repo_runs", "table"),
    Relation("private_repo_runs", "table"),
    Relation("graded_jobs_summary", "view"),
    Relation("plan_catalog", "table", tenant_partitioned=False),
)


def kinds(report):
    return [(f.kind, f.access.role, f.access.relation, f.access.tenant) for f in report.findings]


class TestLeastPrivilege(unittest.TestCase):
    def test_exact_grants_are_least_privilege(self) -> None:
        report = evaluate(
            RELATIONS,
            [
                Grant("analyst", "public_repo_runs", "read", "acme"),
                Grant("analyst", "plan_catalog", "read"),
                Grant("ingest", "private_repo_runs", "write", "acme"),
            ],
            [
                Requirement("analyst", "public_repo_runs", "read", "acme"),
                Requirement("analyst", "plan_catalog", "read"),
                Requirement("ingest", "private_repo_runs", "write", "acme"),
            ],
        )
        self.assertTrue(report.is_least_privilege)
        self.assertEqual(report.findings, ())
        self.assertEqual(
            report.matrix,
            (
                MatrixCell("analyst", "plan_catalog", "read", ("*",)),
                MatrixCell("analyst", "public_repo_runs", "read", ("acme",)),
                MatrixCell("ingest", "private_repo_runs", "write", ("acme",)),
            ),
        )

    def test_missing_grant_is_error(self) -> None:
        report = evaluate(
            RELATIONS, [], [Requirement("analyst", "public_repo_runs", "read", "acme")]
        )
        self.assertEqual(kinds(report), [("missing", "analyst", "public_repo_runs", "acme")])
        self.assertEqual(len(report.errors), 1)
        self.assertFalse(report.is_least_privilege)

    def test_write_does_not_satisfy_read(self) -> None:
        report = evaluate(
            RELATIONS,
            [Grant("ingest", "private_repo_runs", "write", "acme")],
            [Requirement("ingest", "private_repo_runs", "read", "acme")],
        )
        self.assertEqual(
            kinds(report),
            [
                ("missing", "ingest", "private_repo_runs", "acme"),
                ("unused", "ingest", "private_repo_runs", "acme"),
            ],
        )

    def test_grant_for_other_tenant_does_not_cover(self) -> None:
        report = evaluate(
            RELATIONS,
            [Grant("analyst", "public_repo_runs", "read", "globex")],
            [Requirement("analyst", "public_repo_runs", "read", "acme")],
        )
        self.assertEqual(
            kinds(report),
            [
                ("missing", "analyst", "public_repo_runs", "acme"),
                ("unused", "analyst", "public_repo_runs", "globex"),
            ],
        )

    def test_all_tenant_grant_for_specific_need_is_overbroad(self) -> None:
        report = evaluate(
            RELATIONS,
            [Grant("analyst", "public_repo_runs", "read", ALL_TENANTS)],
            [
                Requirement("analyst", "public_repo_runs", "read", "globex"),
                Requirement("analyst", "public_repo_runs", "read", "acme"),
            ],
        )
        self.assertEqual(kinds(report), [("overbroad_tenant", "analyst", "public_repo_runs", "*")])
        self.assertIn("acme, globex", report.findings[0].message)
        self.assertEqual(report.errors, ())

    def test_all_tenant_grant_needed_for_all_tenants_is_fine(self) -> None:
        report = evaluate(
            RELATIONS,
            [Grant("auditor", "graded_jobs_summary", "read")],
            [
                Requirement("auditor", "graded_jobs_summary", "read"),
                Requirement("auditor", "graded_jobs_summary", "read", "acme"),
            ],
        )
        self.assertTrue(report.is_least_privilege)

    def test_specific_grant_under_all_tenant_grant_is_redundant(self) -> None:
        report = evaluate(
            RELATIONS,
            [
                Grant("auditor", "public_repo_runs", "read"),
                Grant("auditor", "public_repo_runs", "read", "acme"),
            ],
            [Requirement("auditor", "public_repo_runs", "read")],
        )
        self.assertEqual(kinds(report), [("redundant", "auditor", "public_repo_runs", "acme")])

    def test_unused_grant_is_warning(self) -> None:
        report = evaluate(RELATIONS, [Grant("analyst", "plan_catalog", "write")], [])
        self.assertEqual(kinds(report), [("unused", "analyst", "plan_catalog", "*")])
        self.assertEqual(len(report.warnings), 1)

    def test_write_grant_on_view_is_error(self) -> None:
        report = evaluate(
            RELATIONS, [Grant("ingest", "graded_jobs_summary", "write", "acme")], []
        )
        self.assertEqual(kinds(report), [("write_on_view", "ingest", "graded_jobs_summary", "acme")])
        self.assertEqual(report.findings[0].severity, "error")

    def test_duplicates_collapse_and_order_is_deterministic(self) -> None:
        grants = [
            Grant("zeta", "public_repo_runs", "read", "b"),
            Grant("alpha", "private_repo_runs", "write", "a"),
            Grant("zeta", "public_repo_runs", "read", "b"),
            Grant("alpha", "graded_jobs_summary", "write", "a"),
        ]
        first = evaluate(RELATIONS, grants, [])
        second = evaluate(reversed(RELATIONS), list(reversed(grants)), [])
        self.assertEqual(first, second)
        self.assertEqual(
            kinds(first),
            [
                ("write_on_view", "alpha", "graded_jobs_summary", "a"),
                ("unused", "alpha", "private_repo_runs", "a"),
                ("unused", "zeta", "public_repo_runs", "b"),
            ],
        )
        self.assertEqual(len(first.matrix), 3)

    def test_matrix_groups_tenants(self) -> None:
        report = evaluate(
            RELATIONS,
            [
                Grant("analyst", "public_repo_runs", "read", "globex"),
                Grant("analyst", "public_repo_runs", "read", "acme"),
            ],
            [],
        )
        self.assertEqual(
            report.matrix,
            (MatrixCell("analyst", "public_repo_runs", "read", ("acme", "globex")),),
        )


class TestOutputs(unittest.TestCase):
    def setUp(self) -> None:
        self.report = evaluate(
            RELATIONS,
            [Grant("analyst", "public_repo_runs", "read")],
            [
                Requirement("analyst", "public_repo_runs", "read", "acme"),
                Requirement("ingest", "private_repo_runs", "write", "acme"),
            ],
        )

    def test_to_dict(self) -> None:
        data = self.report.to_dict()
        self.assertFalse(data["least_privilege"])
        self.assertEqual(data["error_count"], 1)
        self.assertEqual(data["warning_count"], 1)
        self.assertEqual(
            data["matrix"],
            [{"role": "analyst", "relation": "public_repo_runs", "privilege": "read", "tenants": ["*"]}],
        )
        self.assertEqual(
            [f["kind"] for f in data["findings"]], ["missing", "overbroad_tenant"]
        )
        self.assertEqual(data["findings"][0]["role"], "ingest")

    def test_render_markdown(self) -> None:
        text = self.report.render_markdown()
        self.assertIn("**fail** (1 error(s), 1 warning(s))", text)
        self.assertIn("| analyst | public_repo_runs | read | * |", text)
        self.assertIn("- **error** `missing`:", text)
        self.assertTrue(text.endswith("-- The Ormas team\n"))

    def test_render_markdown_pass_has_no_findings_section(self) -> None:
        text = evaluate(RELATIONS, [], []).render_markdown()
        self.assertIn("**pass**", text)
        self.assertNotIn("## Findings", text)


class TestInvalidInput(unittest.TestCase):
    def test_bad_names(self) -> None:
        for bad in ("", "  ", " acme", None, 3):
            with self.subTest(bad=bad), self.assertRaises(PermissionMatrixError):
                Grant("analyst", "public_repo_runs", "read", bad)
            with self.subTest(bad=bad), self.assertRaises(PermissionMatrixError):
                Relation(bad)
            with self.subTest(bad=bad), self.assertRaises(PermissionMatrixError):
                Requirement(bad, "public_repo_runs", "read")

    def test_bad_privilege(self) -> None:
        for bad in ("admin", "READ", "", None):
            with self.subTest(bad=bad), self.assertRaises(PermissionMatrixError):
                Grant("analyst", "public_repo_runs", bad)

    def test_bad_relation_fields(self) -> None:
        with self.assertRaises(PermissionMatrixError):
            Relation("public_repo_runs", "index")
        with self.assertRaises(PermissionMatrixError):
            Relation("public_repo_runs", "table", tenant_partitioned="yes")

    def test_duplicate_relation(self) -> None:
        with self.assertRaisesRegex(PermissionMatrixError, "duplicate"):
            evaluate([Relation("t"), Relation("t", "view")], [], [])

    def test_unknown_relation(self) -> None:
        with self.assertRaisesRegex(PermissionMatrixError, "unknown relation"):
            evaluate(RELATIONS, [Grant("analyst", "missing_table", "read")], [])
        with self.assertRaisesRegex(PermissionMatrixError, "unknown relation"):
            evaluate(RELATIONS, [], [Requirement("analyst", "missing_table", "read")])

    def test_tenant_scope_on_shared_relation(self) -> None:
        with self.assertRaisesRegex(PermissionMatrixError, "shared relation"):
            evaluate(RELATIONS, [Grant("analyst", "plan_catalog", "read", "acme")], [])

    def test_write_requirement_on_view(self) -> None:
        with self.assertRaisesRegex(PermissionMatrixError, "read-only view"):
            evaluate(RELATIONS, [], [Requirement("ingest", "graded_jobs_summary", "write")])

    def test_wrong_entry_types(self) -> None:
        with self.assertRaises(PermissionMatrixError):
            evaluate(["public_repo_runs"], [], [])
        with self.assertRaises(PermissionMatrixError):
            evaluate(RELATIONS, [Requirement("analyst", "public_repo_runs", "read")], [])
        with self.assertRaises(PermissionMatrixError):
            evaluate(RELATIONS, [], [Grant("analyst", "public_repo_runs", "read")])


if __name__ == "__main__":
    unittest.main()
