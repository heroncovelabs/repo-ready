import unittest

from repo_ready.role_grant_least_privilege_lint import RULES, RoleGrantFinding, lint_role_grants

READ_ONLY = ("analytics_reader", "partner_reader")


def rules(sql: str, forbidden: tuple[str, ...] = ()) -> list[tuple[int, str, str, str]]:
    return [(f.line, f.rule, f.role, f.object) for f in lint_role_grants(sql, READ_ONLY, forbidden)]


class TestReadOnlyGrants(unittest.TestCase):
    def test_select_and_usage_grants_are_clean(self) -> None:
        sql = """
            GRANT USAGE ON SCHEMA reporting TO analytics_reader;
            GRANT SELECT ON reporting.orders, reporting.customers TO analytics_reader, partner_reader;
            GRANT SELECT ON ALL TABLES IN SCHEMA reporting TO analytics_reader;
            GRANT CONNECT, TEMP ON DATABASE warehouse TO partner_reader;
            GRANT USAGE, SELECT ON SEQUENCE reporting.order_id_seq TO analytics_reader;
            GRANT EXECUTE ON FUNCTION reporting.total(int) TO analytics_reader;
        """
        self.assertEqual(lint_role_grants(sql, READ_ONLY), [])

    def test_writes_to_other_roles_are_ignored(self) -> None:
        sql = "GRANT ALL ON TABLE orders TO etl_writer; GRANT INSERT ON orders TO app;"
        self.assertEqual(lint_role_grants(sql, READ_ONLY), [])

    def test_each_table_write_privilege_is_reported(self) -> None:
        sql = "GRANT INSERT, UPDATE (status), DELETE, TRUNCATE, REFERENCES, TRIGGER ON orders TO partner_reader;"
        findings = lint_role_grants(sql, READ_ONLY)
        self.assertEqual(
            [f.message for f in findings],
            [
                f"read-only role partner_reader is granted write privilege {privilege} on table public.orders"
                for privilege in ("DELETE", "INSERT", "REFERENCES", "TRIGGER", "TRUNCATE", "UPDATE")
            ],
        )
        self.assertTrue(all(f.rule == "write_privilege" and f.severity == "error" for f in findings))

    def test_all_privileges_on_each_object_class(self) -> None:
        sql = "\n".join(
            [
                "GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA reporting TO analytics_reader;",
                "GRANT UPDATE ON SEQUENCE reporting.order_id_seq TO analytics_reader;",
                "GRANT CREATE ON SCHEMA reporting TO analytics_reader;",
                "GRANT ALL ON DATABASE warehouse TO analytics_reader;",
                "GRANT CREATE ON TABLESPACE fast_disk TO analytics_reader;",
                "GRANT UPDATE ON LARGE OBJECT 1234 TO analytics_reader;",
                "GRANT SET ON PARAMETER work_mem TO analytics_reader;",
                "GRANT ALL ON FUNCTION reporting.total(int) TO analytics_reader;",
            ]
        )
        self.assertEqual(
            rules(sql),
            [
                (1, "write_privilege", "analytics_reader", "all tables in schema reporting"),
                (2, "write_privilege", "analytics_reader", "sequence reporting.order_id_seq"),
                (3, "write_privilege", "analytics_reader", "schema reporting"),
                (4, "write_privilege", "analytics_reader", "database warehouse"),
                (5, "write_privilege", "analytics_reader", "tablespace fast_disk"),
                (6, "write_privilege", "analytics_reader", "large object 1234"),
                (7, "write_privilege", "analytics_reader", "parameter work_mem"),
            ],
        )

    def test_public_grants_apply_to_every_read_only_role(self) -> None:
        findings = lint_role_grants("GRANT INSERT ON orders TO PUBLIC;", READ_ONLY)
        self.assertEqual([(f.rule, f.role) for f in findings], [("write_privilege", "PUBLIC")])
        self.assertIn("PUBLIC (inherited by every read-only role)", findings[0].message)

    def test_group_keyword_and_identifier_case_folding(self) -> None:
        sql = 'GRANT INSERT ON Orders TO GROUP Analytics_Reader; GRANT INSERT ON "Audit" TO "Partner_Reader";'
        self.assertEqual(rules(sql), [(1, "write_privilege", "analytics_reader", "table public.orders")])

    def test_quoted_names_keep_their_case(self) -> None:
        findings = lint_role_grants('GRANT DELETE ON "Sales"."Q1" TO "Partner Reader";', ["Partner Reader"])
        self.assertEqual([(f.role, f.object) for f in findings], [("Partner Reader", "table Sales.Q1")])

    def test_default_schema_qualifies_unqualified_tables(self) -> None:
        findings = lint_role_grants("GRANT INSERT ON orders TO analytics_reader;", READ_ONLY, default_schema="mart")
        self.assertEqual([f.object for f in findings], ["table mart.orders"])


class TestForbiddenTables(unittest.TestCase):
    def test_select_on_forbidden_table_is_reported(self) -> None:
        sql = "GRANT SELECT ON TABLE billing.payment_methods, billing.invoices TO partner_reader;"
        findings = lint_role_grants(sql, READ_ONLY, ["billing.payment_methods"])
        self.assertEqual(
            findings,
            [
                RoleGrantFinding(
                    line=1,
                    rule="forbidden_table",
                    severity="error",
                    role="partner_reader",
                    object="table billing.payment_methods",
                    message="read-only role partner_reader is granted SELECT on forbidden table billing.payment_methods",
                )
            ],
        )

    def test_schema_wide_grant_reaches_forbidden_tables(self) -> None:
        sql = "GRANT SELECT ON ALL TABLES IN SCHEMA billing, public TO analytics_reader;"
        findings = lint_role_grants(sql, READ_ONLY, ["billing.payment_methods", "users", "audit.log"])
        self.assertEqual(
            [f.message for f in findings],
            [
                "read-only role analytics_reader is granted SELECT on forbidden table billing.payment_methods"
                " via all tables in schema billing",
                "read-only role analytics_reader is granted SELECT on forbidden table public.users"
                " via all tables in schema public",
            ],
        )

    def test_forbidden_write_reports_both_rules(self) -> None:
        sql = "GRANT SELECT, INSERT ON users TO analytics_reader;"
        self.assertEqual(
            rules(sql, ("public.users",)),
            [
                (1, "write_privilege", "analytics_reader", "table public.users"),
                (1, "forbidden_table", "analytics_reader", "table public.users"),
            ],
        )

    def test_forbidden_sequence_with_same_name_is_not_a_table(self) -> None:
        sql = "GRANT SELECT ON SEQUENCE users TO analytics_reader;"
        self.assertEqual(rules(sql, ("users",)), [])


class TestRevoke(unittest.TestCase):
    def test_revoke_cancels_earlier_grant(self) -> None:
        sql = """
            GRANT INSERT, SELECT ON orders TO analytics_reader;
            REVOKE INSERT ON orders FROM analytics_reader;
        """
        self.assertEqual(rules(sql), [])

    def test_revoke_all_cancels_every_privilege(self) -> None:
        sql = "GRANT INSERT, DELETE ON users TO analytics_reader; REVOKE ALL PRIVILEGES ON users FROM analytics_reader;"
        self.assertEqual(rules(sql, ("users",)), [])

    def test_schema_wide_revoke_covers_individual_tables(self) -> None:
        sql = """
            GRANT UPDATE ON reporting.orders TO partner_reader;
            REVOKE ALL ON ALL TABLES IN SCHEMA reporting FROM partner_reader CASCADE;
        """
        self.assertEqual(rules(sql), [])

    def test_revoke_from_other_role_or_object_does_not_cancel(self) -> None:
        sql = """
            GRANT UPDATE ON orders TO partner_reader;
            REVOKE UPDATE ON orders FROM analytics_reader;
            REVOKE UPDATE ON customers FROM partner_reader;
            REVOKE UPDATE ON SEQUENCE orders FROM partner_reader;
        """
        self.assertEqual(rules(sql), [(2, "write_privilege", "partner_reader", "table public.orders")])

    def test_revoking_one_privilege_keeps_all_grant(self) -> None:
        sql = "GRANT ALL ON orders TO analytics_reader;\nREVOKE INSERT ON orders FROM analytics_reader;"
        self.assertEqual(rules(sql), [(1, "write_privilege", "analytics_reader", "table public.orders")])

    def test_grant_after_revoke_is_reported_at_new_line(self) -> None:
        sql = "GRANT DELETE ON orders TO analytics_reader;\nREVOKE DELETE ON orders FROM analytics_reader;\n" * 2
        sql += "GRANT DELETE ON orders TO analytics_reader;"
        self.assertEqual(rules(sql), [(5, "write_privilege", "analytics_reader", "table public.orders")])


class TestGrantOptionAndMembership(unittest.TestCase):
    def test_grant_option_is_reported(self) -> None:
        sql = "GRANT SELECT ON orders TO partner_reader WITH GRANT OPTION;"
        findings = lint_role_grants(sql, READ_ONLY)
        self.assertEqual([(f.rule, f.severity) for f in findings], [("grant_option", "warning")])
        self.assertEqual(
            findings[0].message,
            "read-only role partner_reader can re-grant SELECT on table public.orders (WITH GRANT OPTION)",
        )

    def test_revoke_grant_option_for_keeps_privilege(self) -> None:
        sql = """
            GRANT SELECT, UPDATE ON orders TO partner_reader WITH GRANT OPTION;
            REVOKE GRANT OPTION FOR SELECT, UPDATE ON orders FROM partner_reader;
        """
        self.assertEqual(rules(sql), [(2, "write_privilege", "partner_reader", "table public.orders")])

    def test_membership_in_writer_role_is_reported(self) -> None:
        sql = "GRANT etl_writer, analytics_reader TO partner_reader WITH ADMIN OPTION;"
        findings = lint_role_grants(sql, READ_ONLY)
        self.assertEqual([(f.rule, f.role, f.object) for f in findings], [("role_membership", "partner_reader", "role etl_writer")])
        self.assertEqual(
            findings[0].message,
            "read-only role partner_reader is granted membership in role etl_writer, which is not read-only",
        )

    def test_revoked_membership_is_not_reported(self) -> None:
        sql = "GRANT etl_writer TO partner_reader;\nREVOKE etl_writer FROM partner_reader;"
        self.assertEqual(rules(sql), [])

    def test_revoke_admin_option_keeps_membership(self) -> None:
        sql = "GRANT etl_writer TO partner_reader;\nREVOKE ADMIN OPTION FOR etl_writer FROM partner_reader;"
        self.assertEqual(rules(sql), [(1, "role_membership", "partner_reader", "role etl_writer")])


class TestDefaultPrivileges(unittest.TestCase):
    def test_default_write_privileges_are_reported(self) -> None:
        sql = """
            ALTER DEFAULT PRIVILEGES FOR ROLE etl_writer IN SCHEMA reporting
                GRANT SELECT, INSERT ON TABLES TO analytics_reader;
            ALTER DEFAULT PRIVILEGES GRANT USAGE, UPDATE ON SEQUENCES TO partner_reader;
            ALTER DEFAULT PRIVILEGES GRANT EXECUTE ON FUNCTIONS TO partner_reader;
        """
        self.assertEqual(
            rules(sql),
            [
                (2, "write_privilege", "analytics_reader", "default privileges for future tables in schema reporting"),
                (4, "write_privilege", "partner_reader", "default privileges for future sequences"),
            ],
        )

    def test_default_revoke_cancels_default_grant(self) -> None:
        sql = """
            ALTER DEFAULT PRIVILEGES IN SCHEMA reporting GRANT ALL ON TABLES TO analytics_reader;
            ALTER DEFAULT PRIVILEGES IN SCHEMA reporting REVOKE ALL ON TABLES FROM analytics_reader;
        """
        self.assertEqual(rules(sql), [])


class TestParsing(unittest.TestCase):
    def test_comments_strings_and_other_statements_are_skipped(self) -> None:
        sql = """
            -- GRANT INSERT ON orders TO analytics_reader;
            /* GRANT DELETE ON orders
               TO analytics_reader; */
            CREATE TABLE notes (body text DEFAULT 'GRANT INSERT ON orders TO analytics_reader;');
            GRANT TRUNCATE ON orders TO analytics_reader
        """
        self.assertEqual(rules(sql), [(6, "write_privilege", "analytics_reader", "table public.orders")])

    def test_unparsable_statements_are_reported(self) -> None:
        sql = "GRANT SELECT ON orders;\nGRANT FLY ON orders TO analytics_reader;\nREVOKE SELECT ON ALL VIEWS IN SCHEMA x FROM r;"
        findings = lint_role_grants(sql, READ_ONLY)
        self.assertEqual([(f.line, f.rule, f.severity) for f in findings], [(n, "unparsed_statement", "warning") for n in (1, 2, 3)])
        self.assertEqual(findings[0].message, "could not parse privilege statement: GRANT SELECT ON orders")

    def test_long_unparsable_statement_is_truncated(self) -> None:
        sql = "GRANT SELECT ON " + ", ".join(f"t{n}" for n in range(40)) + " TO 'oops';"
        message = lint_role_grants(sql, READ_ONLY)[0].message
        self.assertTrue(message.endswith("..."))
        self.assertLessEqual(len(message.split(": ", 1)[1]), 80)

    def test_findings_are_sorted_and_deterministic(self) -> None:
        sql = """
            GRANT UPDATE ON users TO partner_reader WITH GRANT OPTION;
            GRANT INSERT ON users TO analytics_reader;
        """
        first = lint_role_grants(sql, READ_ONLY, ["users"])
        self.assertEqual(first, lint_role_grants(sql, list(reversed(READ_ONLY)), ["users"]))
        self.assertEqual(
            [(f.line, f.rule, f.role) for f in first],
            [
                (2, "write_privilege", "partner_reader"),
                (2, "forbidden_table", "partner_reader"),
                (2, "grant_option", "partner_reader"),
                (3, "write_privilege", "analytics_reader"),
                (3, "forbidden_table", "analytics_reader"),
            ],
        )
        self.assertEqual(sorted({f.rule for f in first}, key=RULES.index), list(RULES[:3]))
        self.assertEqual(first[0].to_dict()["object"], "table public.users")

    def test_empty_script_has_no_findings(self) -> None:
        self.assertEqual(lint_role_grants("", READ_ONLY), [])
        self.assertEqual(lint_role_grants(" ;; -- nothing\n", READ_ONLY), [])


class TestInvalidInput(unittest.TestCase):
    def test_sql_must_be_a_string(self) -> None:
        with self.assertRaises(TypeError):
            lint_role_grants(b"GRANT SELECT ON t TO r;", READ_ONLY)  # type: ignore[arg-type]

    def test_read_only_roles_are_validated(self) -> None:
        with self.assertRaises(TypeError):
            lint_role_grants("", "analytics_reader")
        with self.assertRaises(TypeError):
            lint_role_grants("", [42])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            lint_role_grants("", [])
        with self.assertRaises(ValueError):
            lint_role_grants("", ["  "])

    def test_forbidden_tables_are_validated(self) -> None:
        for bad in ("a.b.c", "bad name", "1table", ".users"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lint_role_grants("", READ_ONLY, [bad])
        with self.assertRaises(TypeError):
            lint_role_grants("", READ_ONLY, "users")

    def test_default_schema_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            lint_role_grants("", READ_ONLY, default_schema="")

    def test_unterminated_tokens_raise(self) -> None:
        for sql in ("GRANT SELECT ON 't TO r;", 'GRANT SELECT ON "t TO r;', "GRANT SELECT /* ON t TO r;"):
            with self.subTest(sql=sql), self.assertRaises(ValueError):
                lint_role_grants(sql, READ_ONLY)


if __name__ == "__main__":
    unittest.main()
