import unittest

from repo_ready.pgbouncer_compat_config_lint import (
    RULES,
    PgBouncerCompatFinding,
    lint_pgbouncer_compat,
    split_statements,
)

COMPATIBLE = {"autocommit": True, "prepare_threshold": None, "dbname": "public repo"}


def rules(findings: list[PgBouncerCompatFinding]) -> list[tuple[str, str]]:
    return [(finding.location, finding.rule) for finding in findings]


class TestConfigChecks(unittest.TestCase):
    def test_compatible_config_has_no_findings(self) -> None:
        self.assertEqual(lint_pgbouncer_compat(COMPATIBLE), [])

    def test_empty_config_reports_both_settings(self) -> None:
        self.assertEqual(
            rules(lint_pgbouncer_compat({})),
            [
                ("config.autocommit", "autocommit_disabled"),
                ("config.prepare_threshold", "prepare_threshold_enabled"),
            ],
        )

    def test_autocommit_false(self) -> None:
        findings = lint_pgbouncer_compat({**COMPATIBLE, "autocommit": False})
        self.assertEqual(rules(findings), [("config.autocommit", "autocommit_disabled")])
        self.assertIn("autocommit is False", findings[0].message)

    def test_autocommit_non_bool_is_invalid(self) -> None:
        for value in (1, "true", None, 1.0):
            with self.subTest(value=value):
                findings = lint_pgbouncer_compat({**COMPATIBLE, "autocommit": value})
                self.assertEqual(rules(findings), [("config.autocommit", "autocommit_invalid")])

    def test_prepare_threshold_integer_is_enabled(self) -> None:
        for value in (0, 5, 100):
            with self.subTest(value=value):
                findings = lint_pgbouncer_compat({**COMPATIBLE, "prepare_threshold": value})
                self.assertEqual(
                    rules(findings), [("config.prepare_threshold", "prepare_threshold_enabled")]
                )
                self.assertIn(f"prepare_threshold is {value}", findings[0].message)

    def test_prepare_threshold_invalid_types(self) -> None:
        for value in (True, False, "none", 2.5, []):
            with self.subTest(value=value):
                findings = lint_pgbouncer_compat({**COMPATIBLE, "prepare_threshold": value})
                self.assertEqual(
                    rules(findings), [("config.prepare_threshold", "prepare_threshold_invalid")]
                )

    def test_all_findings_are_errors(self) -> None:
        findings = lint_pgbouncer_compat({"autocommit": 0, "prepare_threshold": "x"}, ["LISTEN a; SET x = 1"])
        self.assertTrue(findings)
        self.assertTrue(all(finding.severity == "error" for finding in findings))
        self.assertTrue(all(finding.rule in RULES for finding in findings))


class TestStatementChecks(unittest.TestCase):
    def test_session_set_is_reported(self) -> None:
        for sql in ("SET search_path TO app", "set statement_timeout = 5000", "SET SESSION work_mem = '64MB'", "SET ROLE graded"):
            with self.subTest(sql=sql):
                findings = lint_pgbouncer_compat(COMPATIBLE, [sql])
                self.assertEqual(rules(findings), [("statements[0]", "session_set")])

    def test_transaction_scoped_set_is_allowed(self) -> None:
        statements = [
            "SET LOCAL statement_timeout = 1000",
            "SET TRANSACTION ISOLATION LEVEL SERIALIZABLE",
            "SET CONSTRAINTS ALL DEFERRED",
            "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY",
        ]
        self.assertEqual(lint_pgbouncer_compat(COMPATIBLE, statements), [])

    def test_listen_is_reported(self) -> None:
        findings = lint_pgbouncer_compat(COMPATIBLE, ["  listen   private_repo_events "])
        self.assertEqual(rules(findings), [("statements[0]", "session_listen")])
        self.assertIn("LISTEN", findings[0].message)
        self.assertTrue(findings[0].message.endswith("listen private_repo_events"))

    def test_other_statements_are_ignored(self) -> None:
        statements = ["SELECT 1", "NOTIFY events", "UNLISTEN *", "UPDATE t SET a = 1", "INSERT INTO t VALUES ('SET x')"]
        self.assertEqual(lint_pgbouncer_compat(COMPATIBLE, statements), [])

    def test_multiple_statements_per_string_and_order(self) -> None:
        findings = lint_pgbouncer_compat(
            {"autocommit": False, "prepare_threshold": None},
            ["SELECT 1; SET a = 1; LISTEN b", "SET LOCAL c = 2", "LISTEN d"],
        )
        self.assertEqual(
            rules(findings),
            [
                ("config.autocommit", "autocommit_disabled"),
                ("statements[0]", "session_set"),
                ("statements[0]", "session_listen"),
                ("statements[2]", "session_listen"),
            ],
        )

    def test_comments_do_not_hide_or_create_statements(self) -> None:
        statements = [
            "-- SET hidden = 1\nSELECT 1",
            "/* LISTEN hidden */ SELECT 2",
            "/* leading */ SET visible = 1",
        ]
        findings = lint_pgbouncer_compat(COMPATIBLE, statements)
        self.assertEqual(rules(findings), [("statements[2]", "session_set")])

    def test_generator_statements_are_accepted(self) -> None:
        findings = lint_pgbouncer_compat(COMPATIBLE, (sql for sql in ["LISTEN x"]))
        self.assertEqual(rules(findings), [("statements[0]", "session_listen")])

    def test_results_are_deterministic(self) -> None:
        args = ({"autocommit": False}, ["SET a = 1; LISTEN b"])
        self.assertEqual(lint_pgbouncer_compat(*args), lint_pgbouncer_compat(*args))

    def test_to_dict(self) -> None:
        finding = lint_pgbouncer_compat(COMPATIBLE, ["LISTEN graded"])[0]
        self.assertEqual(
            finding.to_dict(),
            {
                "location": "statements[0]",
                "rule": "session_listen",
                "severity": "error",
                "message": "session-level LISTEN is not safe under transaction pooling: LISTEN graded",
            },
        )


class TestSplitStatements(unittest.TestCase):
    def test_splits_and_drops_empty(self) -> None:
        self.assertEqual(split_statements(" SELECT 1 ;; SELECT 2;"), ["SELECT 1", "SELECT 2"])

    def test_quoted_semicolons_do_not_split(self) -> None:
        self.assertEqual(
            split_statements("SELECT 'a;b', \"c;d\"; SELECT 'it''s;'"),
            ["SELECT 'a;b', \"c;d\"", "SELECT 'it''s;'"],
        )

    def test_comments_are_removed(self) -> None:
        self.assertEqual(split_statements("SELECT 1 -- ; trailing\n; /* ; */ SELECT 2"), ["SELECT 1", "SELECT 2"])

    def test_unterminated_quote_and_comment(self) -> None:
        self.assertEqual(split_statements("SELECT 'open; x"), ["SELECT 'open; x"])
        self.assertEqual(split_statements("SELECT 1 /* open; x"), ["SELECT 1"])

    def test_empty_input(self) -> None:
        self.assertEqual(split_statements(""), [])
        self.assertEqual(split_statements("  -- only a comment"), [])


class TestInvalidInput(unittest.TestCase):
    def test_config_must_be_mapping(self) -> None:
        for config in (None, [], "autocommit=True", [("autocommit", True)]):
            with self.subTest(config=config):
                with self.assertRaises(TypeError):
                    lint_pgbouncer_compat(config)  # type: ignore[arg-type]

    def test_config_keys_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            lint_pgbouncer_compat({1: True})  # type: ignore[dict-item]

    def test_statements_must_not_be_bare_string(self) -> None:
        for statements in ("SET a = 1", b"SET a = 1"):
            with self.subTest(statements=statements):
                with self.assertRaises(TypeError):
                    lint_pgbouncer_compat(COMPATIBLE, statements)  # type: ignore[arg-type]

    def test_statements_must_be_iterable_of_str(self) -> None:
        with self.assertRaises(TypeError):
            lint_pgbouncer_compat(COMPATIBLE, 5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lint_pgbouncer_compat(COMPATIBLE, ["SELECT 1", None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
