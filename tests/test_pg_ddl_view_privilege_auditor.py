import unittest

from repo_ready.pg_ddl_view_privilege_auditor import (
    RULES,
    SEVERITIES,
    ViewPrivilegeFinding,
    audit_view_privileges,
)

TENANTS = {
    "acme_app": "tenant_acme",
    "acme_reader": "tenant_acme",
    "globex_app": "tenant_globex",
}


def audit(sql: str) -> list[ViewPrivilegeFinding]:
    return audit_view_privileges(sql, TENANTS)


def rules(findings: list[ViewPrivilegeFinding]) -> list[str]:
    return [finding.rule for finding in findings]


class TestCleanDdl(unittest.TestCase):
    def test_empty_and_comment_only_text_has_no_findings(self) -> None:
        self.assertEqual(audit(""), [])
        self.assertEqual(audit("-- nothing\n/* still\nnothing */\n;;\n"), [])

    def test_isolated_tenant_setup_is_clean(self) -> None:
        sql = """
        CREATE VIEW tenant_acme.open_orders WITH (security_invoker = true) AS
            SELECT o.id, c.name
            FROM tenant_acme.orders o
            JOIN tenant_acme.customers AS c ON c.id = o.customer_id
            LEFT JOIN shared.currencies cur ON cur.code = o.currency
            WHERE o.status = 'open from tenant_globex.orders';
        GRANT USAGE ON SCHEMA tenant_acme TO acme_app, acme_reader;
        GRANT SELECT ON tenant_acme.open_orders TO acme_reader;
        GRANT SELECT ON ALL TABLES IN SCHEMA tenant_acme TO acme_reader;
        GRANT SELECT ON shared.currencies TO PUBLIC;
        GRANT acme_reader TO acme_app;
        GRANT CONNECT ON DATABASE app TO PUBLIC;
        REVOKE ALL ON SCHEMA tenant_globex FROM PUBLIC;
        """
        self.assertEqual(audit(sql), [])

    def test_materialized_view_does_not_need_security_invoker(self) -> None:
        sql = "CREATE MATERIALIZED VIEW tenant_acme.daily AS SELECT * FROM tenant_acme.orders;"
        self.assertEqual(audit(sql), [])

    def test_security_invoker_without_value_counts_as_true(self) -> None:
        sql = "CREATE VIEW tenant_acme.v WITH (security_barrier, security_invoker) AS SELECT 1 FROM tenant_acme.t;"
        self.assertEqual(audit(sql), [])


class TestViewRules(unittest.TestCase):
    def test_cross_tenant_reference_through_join_and_comma_list(self) -> None:
        sql = (
            "CREATE OR REPLACE VIEW tenant_acme.leak WITH (security_invoker = on) AS\n"
            "SELECT * FROM tenant_acme.orders o, tenant_globex.orders g\n"
            "JOIN tenant_globex.invoices i ON i.order_id = g.id;"
        )
        findings = audit(sql)
        self.assertEqual(rules(findings), ["cross_tenant_reference", "cross_tenant_reference"])
        self.assertEqual(
            [finding.message for finding in findings],
            [
                "view tenant_acme.leak in tenant schema tenant_acme reads tenant_globex.invoices "
                "from tenant schema tenant_globex",
                "view tenant_acme.leak in tenant schema tenant_acme reads tenant_globex.orders "
                "from tenant schema tenant_globex",
            ],
        )
        self.assertEqual({finding.subject for finding in findings}, {"tenant_acme.leak"})
        self.assertEqual({finding.line for finding in findings}, {1})

    def test_cross_tenant_reference_inside_subquery(self) -> None:
        sql = (
            "CREATE VIEW tenant_acme.v WITH (security_invoker=true) AS SELECT * FROM tenant_acme.t "
            "WHERE id IN (SELECT id FROM tenant_globex.t);"
        )
        self.assertEqual(rules(audit(sql)), ["cross_tenant_reference"])

    def test_view_outside_tenant_schemas_may_read_any_tenant(self) -> None:
        sql = "CREATE VIEW reporting.all_orders AS SELECT * FROM tenant_acme.orders UNION ALL SELECT * FROM tenant_globex.orders;"
        self.assertEqual(audit(sql), [])

    def test_missing_security_invoker(self) -> None:
        sql = "CREATE VIEW tenant_acme.v WITH (security_invoker = false) AS SELECT 1 FROM tenant_acme.t;"
        self.assertEqual(
            audit(sql),
            [
                ViewPrivilegeFinding(
                    1,
                    "missing_security_invoker",
                    "warning",
                    "tenant_acme.v",
                    "view tenant_acme.v runs with its owner's privileges; set security_invoker = true",
                )
            ],
        )

    def test_unqualified_view_and_relation(self) -> None:
        findings = audit("CREATE VIEW recent AS SELECT * FROM orders;")
        self.assertEqual(rules(findings), ["unqualified_reference", "unqualified_reference"])
        self.assertEqual(
            [finding.message for finding in findings],
            ["view recent is not schema-qualified", "view recent reads unqualified relation orders"],
        )

    def test_cte_names_and_function_sources_are_not_relations(self) -> None:
        sql = """
        CREATE VIEW tenant_acme.v WITH (security_invoker = true) AS
        WITH recent AS (SELECT * FROM tenant_acme.orders), totals AS MATERIALIZED (SELECT 1 AS n)
        SELECT EXTRACT(year FROM r.created_at), substring(r.code FROM 2), r.a IS DISTINCT FROM r.b
        FROM recent r CROSS JOIN totals, generate_series(1, 3) g;
        """
        self.assertEqual(audit(sql), [])

    def test_quoted_identifiers_keep_case(self) -> None:
        sql = 'CREATE VIEW "Tenant_Acme".v AS SELECT 1 FROM "tenant_globex".t;'
        self.assertEqual(audit(sql), [])
        tenants = {"acme_app": "Tenant_Acme", "globex_app": "tenant_globex"}
        findings = audit_view_privileges(sql, tenants)
        self.assertEqual(rules(findings), ["cross_tenant_reference", "missing_security_invoker"])

    def test_line_numbers_follow_statement_start(self) -> None:
        sql = "-- header\n\nCREATE VIEW tenant_acme.v AS\nSELECT 1 FROM tenant_acme.t;"
        self.assertEqual([finding.line for finding in audit(sql)], [3])


class TestObjectGrantRules(unittest.TestCase):
    def test_cross_tenant_grant_on_table(self) -> None:
        findings = audit("GRANT SELECT, UPDATE (note) ON TABLE tenant_acme.orders TO acme_app, globex_app;")
        self.assertEqual(
            findings,
            [
                ViewPrivilegeFinding(
                    1,
                    "cross_tenant_grant",
                    "error",
                    "tenant_acme.orders",
                    "SELECT, UPDATE on tenant_acme.orders is granted to role globex_app of tenant schema tenant_globex",
                )
            ],
        )

    def test_cross_tenant_schema_usage(self) -> None:
        findings = audit("GRANT USAGE ON SCHEMA tenant_acme, tenant_globex TO acme_app;")
        self.assertEqual(rules(findings), ["cross_tenant_grant"])
        self.assertEqual(findings[0].subject, "schema tenant_globex")

    def test_public_grant_and_group_keyword(self) -> None:
        findings = audit("GRANT SELECT ON ALL TABLES IN SCHEMA tenant_acme TO GROUP public;")
        self.assertEqual(rules(findings), ["public_grant"])
        self.assertEqual(findings[0].message, "SELECT on all tables in schema tenant_acme is granted to PUBLIC")

    def test_grant_option_on_tenant_object(self) -> None:
        findings = audit("GRANT SELECT ON tenant_acme.orders TO acme_reader WITH GRANT OPTION GRANTED BY admin;")
        self.assertEqual(rules(findings), ["grant_option"])
        self.assertEqual(findings[0].severity, "warning")

    def test_write_grant_on_view_by_name_and_through_schema(self) -> None:
        sql = """
        CREATE VIEW tenant_acme.summary WITH (security_invoker = true) AS SELECT 1 FROM tenant_acme.t;
        GRANT INSERT, DELETE ON tenant_acme.summary TO acme_app;
        GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA tenant_acme TO acme_app;
        GRANT SELECT ON tenant_acme.summary TO acme_reader;
        """
        findings = audit(sql)
        self.assertEqual(rules(findings), ["write_grant_on_view", "write_grant_on_view"])
        self.assertEqual([finding.line for finding in findings], [3, 4])
        self.assertEqual(findings[0].message, "DELETE, INSERT on read-only view tenant_acme.summary is granted")
        self.assertEqual(findings[1].message, "ALL on read-only view tenant_acme.summary is granted")

    def test_write_grant_applies_to_views_outside_tenant_schemas(self) -> None:
        sql = "CREATE VIEW reporting.v AS SELECT 1 FROM reporting.t; GRANT UPDATE ON reporting.v TO analyst;"
        self.assertEqual(rules(audit(sql)), ["write_grant_on_view"])

    def test_unqualified_granted_object(self) -> None:
        findings = audit("GRANT SELECT ON orders TO acme_app;")
        self.assertEqual(rules(findings), ["unqualified_reference"])
        self.assertEqual(findings[0].message, "granted object orders is not schema-qualified")

    def test_function_grant_uses_schema_of_name(self) -> None:
        sql = "GRANT EXECUTE ON FUNCTION tenant_globex.total(integer, text) TO acme_app;"
        self.assertEqual(rules(audit(sql)), ["cross_tenant_grant"])

    def test_untrusted_roles_outside_map_are_ignored(self) -> None:
        self.assertEqual(audit("GRANT ALL ON SCHEMA tenant_acme TO platform_admin;"), [])

    def test_default_privileges_leak(self) -> None:
        sql = (
            "ALTER DEFAULT PRIVILEGES FOR ROLE acme_app IN SCHEMA tenant_acme "
            "GRANT SELECT ON TABLES TO globex_app WITH GRANT OPTION;"
        )
        findings = audit(sql)
        self.assertEqual(rules(findings), ["cross_tenant_grant", "grant_option"])
        self.assertEqual(findings[0].subject, "default privileges in schema tenant_acme")

    def test_default_privileges_without_schema_are_skipped(self) -> None:
        self.assertEqual(audit("ALTER DEFAULT PRIVILEGES GRANT SELECT ON TABLES TO PUBLIC;"), [])


class TestRoleGrantRules(unittest.TestCase):
    def test_cross_tenant_role_membership(self) -> None:
        findings = audit("GRANT acme_reader TO globex_app;")
        self.assertEqual(
            findings,
            [
                ViewPrivilegeFinding(
                    1,
                    "cross_tenant_grant",
                    "error",
                    "acme_reader",
                    "membership in tenant role acme_reader is granted to role globex_app "
                    "of tenant schema tenant_globex",
                )
            ],
        )

    def test_role_membership_to_public_and_admin_option(self) -> None:
        findings = audit("GRANT acme_reader TO PUBLIC WITH ADMIN OPTION;")
        self.assertEqual(rules(findings), ["public_grant", "grant_option"])

    def test_non_tenant_role_membership_is_ignored(self) -> None:
        self.assertEqual(audit("GRANT readonly TO acme_app, globex_app;"), [])


class TestOrderingAndDeterminism(unittest.TestCase):
    def test_findings_sorted_by_severity_then_line(self) -> None:
        sql = """
        CREATE VIEW tenant_acme.v AS SELECT 1 FROM tenant_acme.t;
        GRANT SELECT ON tenant_acme.t TO globex_app;
        """
        findings = audit(sql)
        self.assertEqual(rules(findings), ["cross_tenant_grant", "missing_security_invoker"])
        self.assertEqual([finding.line for finding in findings], [3, 2])

    def test_repeated_runs_are_identical(self) -> None:
        sql = "GRANT acme_app TO globex_app; CREATE VIEW v AS SELECT * FROM a, b;"
        first = [finding.to_dict() for finding in audit(sql)]
        self.assertEqual(first, [finding.to_dict() for finding in audit(sql)])
        self.assertEqual(
            set(first[0]),
            {"line", "rule", "severity", "subject", "message"},
        )

    def test_public_constants(self) -> None:
        self.assertEqual(SEVERITIES, ("error", "warning"))
        self.assertEqual(len(RULES), len(set(RULES)))
        self.assertIn("cross_tenant_reference", RULES)


class TestInvalidInput(unittest.TestCase):
    def test_sql_text_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            audit_view_privileges(b"GRANT x TO y;", TENANTS)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_view_privileges(None, TENANTS)  # type: ignore[arg-type]

    def test_tenant_roles_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            audit_view_privileges("", [("acme_app", "tenant_acme")])  # type: ignore[arg-type]

    def test_tenant_roles_must_hold_strings(self) -> None:
        with self.assertRaises(TypeError):
            audit_view_privileges("", {"acme_app": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            audit_view_privileges("", {2: "tenant_acme"})  # type: ignore[dict-item]

    def test_tenant_roles_must_not_be_empty_or_blank(self) -> None:
        for tenants in ({}, {"": "tenant_acme"}, {"acme_app": "  "}, {"PUBLIC": "tenant_acme"}):
            with self.subTest(tenants=tenants), self.assertRaises(ValueError):
                audit_view_privileges("", tenants)

    def test_unparseable_statements_are_ignored(self) -> None:
        self.assertEqual(audit("SELECT 1; GRANT; CREATE VIEW; INSERT INTO t VALUES ('GRANT x TO PUBLIC');"), [])


if __name__ == "__main__":
    unittest.main()
