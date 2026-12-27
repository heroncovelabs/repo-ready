import unittest

from repo_ready.env_contract_checker_d27o9b_142 import (
    ANNOTATION_TYPES,
    ISSUE_KINDS,
    MASK,
    ContractIssue,
    ContractReport,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000 # type: int
export DEBUG=false  # type: bool
APP_NAME="Repo Ready"
API_TOKEN=  # type: secret
OPTIONAL_HOST=
"""


def kinds(report: ContractReport) -> list[str]:
    return [issue.kind for issue in report.issues]


class TestConstants(unittest.TestCase):
    def test_annotation_types(self) -> None:
        self.assertEqual(ANNOTATION_TYPES, ("str", "int", "bool", "url", "secret"))

    def test_issue_kinds_unique(self) -> None:
        self.assertEqual(len(ISSUE_KINDS), len(set(ISSUE_KINDS)))

    def test_mask_constant(self) -> None:
        self.assertEqual(MASK, "********")


class TestParseEnvExample(unittest.TestCase):
    def test_parses_variables_and_annotations(self) -> None:
        variables, issues = parse_env_example(EXAMPLE)
        self.assertEqual(issues, [])
        self.assertEqual(list(variables), ["DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "API_TOKEN", "OPTIONAL_HOST"])
        self.assertEqual(variables["DATABASE_URL"].type, "url")
        self.assertEqual(variables["DATABASE_URL"].example, "postgres://localhost:5432/app")
        self.assertEqual(variables["PORT"].type, "int")
        self.assertEqual(variables["PORT"].example, "8000")
        self.assertEqual(variables["DEBUG"].type, "bool")
        self.assertEqual(variables["DEBUG"].example, "false")
        self.assertEqual(variables["APP_NAME"].type, "str")
        self.assertEqual(variables["APP_NAME"].example, "Repo Ready")
        self.assertEqual(variables["PORT"].line, 3)

    def test_required_flag_follows_example_value(self) -> None:
        variables, _ = parse_env_example(EXAMPLE)
        self.assertTrue(variables["PORT"].required)
        self.assertFalse(variables["OPTIONAL_HOST"].required)

    def test_secret_flag(self) -> None:
        variables, _ = parse_env_example(EXAMPLE)
        self.assertTrue(variables["API_TOKEN"].secret)
        self.assertEqual(variables["API_TOKEN"].type, "secret")
        self.assertFalse(variables["PORT"].secret)

    def test_sensitive_name_is_secret_without_annotation(self) -> None:
        variables, _ = parse_env_example("DB_PASSWORD=hunter2\n")
        self.assertTrue(variables["DB_PASSWORD"].secret)

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env_example(""), ({}, []))
        self.assertEqual(parse_env_example("# only a comment\n\n"), ({}, []))

    def test_bom_and_crlf(self) -> None:
        variables, issues = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual(issues, [])
        self.assertEqual(list(variables), ["A", "B"])

    def test_single_quoted_value_keeps_hash(self) -> None:
        variables, _ = parse_env_example("TOKENLESS='abc # def'\n")
        self.assertEqual(variables["TOKENLESS"].example, "abc # def")

    def test_quoted_value_with_inline_annotation(self) -> None:
        variables, issues = parse_env_example('PORT="8080"  # type: int\n')
        self.assertEqual(issues, [])
        self.assertEqual(variables["PORT"].example, "8080")
        self.assertEqual(variables["PORT"].type, "int")

    def test_hash_without_space_is_part_of_value(self) -> None:
        variables, _ = parse_env_example("PORT=80#http\n")
        self.assertEqual(variables["PORT"].example, "80#http")
        self.assertEqual(variables["PORT"].type, "str")

    def test_malformed_line(self) -> None:
        variables, issues = parse_env_example("not an assignment\n1BAD=x\n")
        self.assertEqual(variables, {})
        self.assertEqual([issue.kind for issue in issues], ["malformed_line", "malformed_line"])
        self.assertEqual([issue.line for issue in issues], [1, 2])

    def test_unterminated_quote(self) -> None:
        variables, issues = parse_env_example('QUOTE="open\n')
        self.assertEqual(variables, {})
        self.assertEqual(issues[0].kind, "malformed_line")
        self.assertIn("unterminated quote", issues[0].message)

    def test_unknown_annotation(self) -> None:
        variables, issues = parse_env_example("PORT=80 # type: float\n")
        self.assertEqual(variables, {})
        self.assertEqual(issues[0].kind, "malformed_line")
        self.assertIn("'float'", issues[0].message)

    def test_duplicate_key_first_wins(self) -> None:
        variables, issues = parse_env_example("PORT=80 # type: int\nPORT=abc\n")
        self.assertEqual(variables["PORT"].line, 1)
        self.assertEqual(variables["PORT"].example, "80")
        self.assertEqual([issue.kind for issue in issues], ["duplicate_key"])
        self.assertEqual(issues[0].line, 2)
        self.assertIn("line 1 wins", issues[0].message)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestMasking(unittest.TestCase):
    def test_is_sensitive_name(self) -> None:
        for name in ["API_TOKEN", "db_password", "AUTH_SECRET", "PASSWD", "API_KEY", "MY_PRIVATE_KEY"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "DATABASE_URL", "APP_NAME"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("PORT", "8080"), "8080")
        self.assertEqual(mask_value("PORT", "8080", secret=True), MASK)
        self.assertEqual(mask_value("API_TOKEN", "abc"), MASK)
        self.assertIsNone(mask_value("PORT", None))

    def test_secret_annotated_mismatch_never_leaks(self) -> None:
        raw = "x" * 3 + "leak"
        report = check_env_contract("ADMIN_URL=http://a.b # type: url\nDB_PASSWORD=\n", {"ADMIN_URL": "http://a.b", "DB_PASSWORD": raw})
        self.assertEqual(kinds(report), [])
        report = check_env_contract("ADMIN_URL=http://a.b # type: url\n", {"ADMIN_URL": "http://a.b", "DB_PASSWORD": raw})
        self.assertEqual(kinds(report), ["extra_undocumented"])
        self.assertEqual(report.issues[0].value, MASK)
        self.assertNotIn(raw, repr(report))

    def test_plain_url_mismatch_shows_value(self) -> None:
        report = check_env_contract("ADMIN_URL=http://a.b # type: url\n", {"ADMIN_URL": "not-a-url"})
        self.assertEqual(kinds(report), ["type_mismatch"])
        self.assertEqual(report.issues[0].value, "not-a-url")

    def test_secret_annotation_mismatch_masked(self) -> None:
        report = check_env_contract("API_CRED=abc # type: secret\n", {"API_CRED": "x"})
        self.assertEqual(kinds(report), [])
        report = check_env_contract("NUM=1 # type: int\nSTRIPE_KEY=zz # type: int\n", {"NUM": "1", "STRIPE_KEY": "raw-secret"})
        self.assertEqual(kinds(report), ["type_mismatch"])
        self.assertEqual(report.issues[0].variable, "STRIPE_KEY")
        self.assertEqual(report.issues[0].value, MASK)
        self.assertNotIn("raw-secret", repr(report))

    def test_sensitive_name_value_is_masked_in_type_error(self) -> None:
        secret = "not-an-int-value"
        report = check_env_contract("API_KEY=1 # type: int\n", {"API_KEY": secret})
        self.assertEqual(kinds(report), ["type_mismatch"])
        self.assertEqual(report.issues[0].value, MASK)
        self.assertNotIn(secret, repr(report))

    def test_extra_sensitive_value_masked(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "STRIPE_SECRET": "sk_live_123"})
        extra = report.issues[0]
        self.assertEqual(extra.kind, "extra_undocumented")
        self.assertEqual(extra.value, MASK)
        self.assertNotIn("sk_live_123", repr(report))

    def test_extra_plain_value_visible(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "EXTRA": "hello"})
        self.assertEqual(report.issues[0].value, "hello")

    def test_secret_value_never_in_report_for_valid_candidate(self) -> None:
        report = check_env_contract("API_TOKEN=\n", {"API_TOKEN": "abcdef"})
        self.assertTrue(report.ok)
        self.assertNotIn("abcdef", repr(report))


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_is_ok(self) -> None:
        candidate = {
            "DATABASE_URL": "https://db.example.com/app",
            "PORT": "8000",
            "DEBUG": "yes",
            "APP_NAME": "anything at all",
            "API_TOKEN": "tok",
        }
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(report.issues, ())
        self.assertTrue(report.ok)
        self.assertEqual((report.documented, report.required), (6, 4))

    def test_empty_template_and_candidate(self) -> None:
        report = check_env_contract("", {})
        self.assertEqual(report, ContractReport(issues=(), documented=0, required=0))
        self.assertTrue(report.ok)

    def test_optional_missing_is_not_an_issue(self) -> None:
        report = check_env_contract("OPTIONAL_HOST=\n", {})
        self.assertTrue(report.ok)

    def test_empty_candidate_value_for_optional_is_ok(self) -> None:
        report = check_env_contract("OPTIONAL_PORT= # type: int\n", {"OPTIONAL_PORT": ""})
        self.assertTrue(report.ok)

    def test_report_is_deterministic(self) -> None:
        candidate = {"Z": "1", "A": "2"}
        self.assertEqual(
            check_env_contract("B=1\n", candidate),
            check_env_contract("B=1\n", dict(reversed(list(candidate.items())))),
        )


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required(self) -> None:
        report = check_env_contract("PORT=8000 # type: int\nHOST=localhost\n", {"PORT": "80"})
        self.assertEqual(kinds(report), ["missing_required"])
        issue = report.issues[0]
        self.assertEqual((issue.variable, issue.line), ("HOST", 2))
        self.assertIsNone(issue.value)
        self.assertFalse(report.ok)

    def test_empty_required_counts_as_missing(self) -> None:
        report = check_env_contract("HOST=localhost\n", {"HOST": ""})
        self.assertEqual(kinds(report), ["missing_required"])

    def test_extra_undocumented(self) -> None:
        report = check_env_contract("PORT=8000\n", {"PORT": "8000", "ZZ": "x", "AA": "y"})
        self.assertEqual(kinds(report), ["extra_undocumented", "extra_undocumented"])
        self.assertEqual([issue.variable for issue in report.issues], ["AA", "ZZ"])
        self.assertEqual(report.issues[0].line, 0)
        self.assertEqual(report.issues[0].value, "y")

    def test_extra_is_not_failure_pattern_check(self) -> None:
        report = check_env_contract("", {"X": "1"})
        self.assertEqual(kinds(report), ["extra_undocumented"])


class TestTypeErrors(unittest.TestCase):
    def check(self, annotation: str, value: str) -> list[str]:
        return kinds(check_env_contract(f"V=1 # type: {annotation}\n", {"V": value}))

    def test_valid_values(self) -> None:
        for annotation, value in [
            ("int", "-42"),
            ("int", "+7"),
            ("bool", "YES"),
            ("bool", "0"),
            ("url", "https://example.com/x"),
            ("str", "anything"),
            ("secret", "whatever"),
        ]:
            with self.subTest(annotation=annotation, value=value):
                self.assertEqual(self.check(annotation, value), [])

    def test_invalid_values(self) -> None:
        for annotation, value in [
            ("int", "4.2"),
            ("int", "abc"),
            ("bool", "maybe"),
            ("url", "localhost"),
            ("url", "://missing-scheme"),
        ]:
            with self.subTest(annotation=annotation, value=value):
                self.assertEqual(self.check(annotation, value), ["type_mismatch"])

    def test_type_mismatch_reports_line_and_plain_value(self) -> None:
        report = check_env_contract("PORT=80 # type: int\n", {"PORT": "eighty"})
        issue = report.issues[0]
        self.assertEqual((issue.kind, issue.variable, issue.line), ("type_mismatch", "PORT", 1))
        self.assertEqual(issue.value, "eighty")
        self.assertFalse(report.ok)

    def test_untyped_variable_accepts_anything(self) -> None:
        self.assertEqual(kinds(check_env_contract("NAME=x\n", {"NAME": "anything"})), [])

    def test_issues_sorted_by_kind(self) -> None:
        report = check_env_contract(
            "A=1 # type: int\nB=\nC=2\n",
            {"A": "x", "Q": "1"},
        )
        self.assertEqual(kinds(report), ["missing_required", "type_mismatch", "extra_undocumented"])
        self.assertIsInstance(report.issues[0], ContractIssue)


class TestInputErrors(unittest.TestCase):
    def test_template_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(None, {})  # type: ignore[arg-type]

    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]

    def test_candidate_keys_and_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "1"})  # type: ignore[dict-item]


class TestReportRecords(unittest.TestCase):
    def test_issue_is_frozen(self) -> None:
        issue = ContractIssue("missing_required", "A", 1, "msg")
        with self.assertRaises(AttributeError):
            issue.kind = "other"  # type: ignore[misc]

    def test_malformed_template_line_counts_in_report(self) -> None:
        report = check_env_contract("garbage line\n", {})
        self.assertEqual(kinds(report), ["malformed_line"])
        self.assertFalse(report.ok)


if __name__ == "__main__":
    unittest.main()
