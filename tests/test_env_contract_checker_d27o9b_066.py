import unittest

from repo_ready import env_contract_checker_d27o9b_066 as checker
from repo_ready.env_contract_checker_d27o9b_066 import (
    MASK,
    ContractReport,
    check_env_contract,
    is_sensitive,
    masked_value,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=https://db.example.com/app  # type: url
PORT=8080 # type: int
export DEBUG="false" # type: bool
API_TOKEN='abc # def' # type: secret
APP_NAME="Repo Ready"
"""


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_types_and_kinds(self) -> None:
        self.assertEqual(checker.TYPES, ("int", "bool", "url", "secret"))
        self.assertEqual(checker.KINDS, ("missing_required", "type_mismatch", "extra_undocumented"))


class TestParse(unittest.TestCase):
    def test_parses_names_types_and_lines(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(s.name, s.type, s.line) for s in specs],
            [
                ("DATABASE_URL", "url", 2),
                ("PORT", "int", 3),
                ("DEBUG", "bool", 4),
                ("API_TOKEN", "secret", 5),
                ("APP_NAME", None, 6),
            ],
        )

    def test_quoted_value_keeps_hash(self) -> None:
        specs = parse_env_example("TOKEN='abc # def'\n")
        self.assertEqual(specs[0].name, "TOKEN")
        self.assertIsNone(specs[0].type)

    def test_blank_and_comment_lines_skipped(self) -> None:
        self.assertEqual(parse_env_example("\n# note\n   \n"), ())

    def test_empty_text(self) -> None:
        self.assertEqual(parse_env_example(""), ())

    def test_empty_value_allowed(self) -> None:
        self.assertEqual(parse_env_example("A=\n")[0].name, "A")

    def test_hash_without_space_is_value(self) -> None:
        specs = parse_env_example("A=x#int\n")
        self.assertIsNone(specs[0].type)

    def test_sensitive_property(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual([s.sensitive for s in specs], [False, False, False, True, False])

    def test_non_text_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_malformed_line_rejected(self) -> None:
        for text in ["not an assignment\n", "1BAD=x\n", 'Q="open\n', "T='a' b\n"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_unknown_annotation_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A=1 # type: float\n")

    def test_annotation_without_type_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A=1 # type:\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A=1\nA=2\n")

    def test_error_message_does_not_echo_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('SECRET_KEY="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_is_ok(self) -> None:
        candidate = {
            "DATABASE_URL": "postgres://localhost:5432/app",
            "PORT": "-80",
            "DEBUG": "YES",
            "API_TOKEN": "anything at all",
            "APP_NAME": "Repo Ready",
        }
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(render_report(report), "ok")

    def test_empty_template_and_candidate(self) -> None:
        report = check_env_contract("", {})
        self.assertTrue(report.ok)

    def test_empty_template_flags_extra_keys(self) -> None:
        report = check_env_contract("", {"X": "1"})
        self.assertEqual([f.kind for f in report.findings], ["extra_undocumented"])


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        report = check_env_contract("A=1\nB=2\n", {"A": "1"})
        self.assertEqual(
            report.findings,
            (checker.ContractFinding("missing_required", "B", "B is required but missing or empty"),),
        )

    def test_empty_value_counts_as_missing(self) -> None:
        report = check_env_contract("A=1\n", {"A": ""})
        self.assertEqual([f.kind for f in report.findings], ["missing_required"])

    def test_extra_undocumented_key(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "ZED": "x", "BETA": "y"})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [
            ("extra_undocumented", "BETA"),
            ("extra_undocumented", "ZED"),
        ])
        self.assertEqual(report.findings[1].message, "ZED=x is set but not documented in .env.example")

    def test_findings_sorted_by_kind_then_key(self) -> None:
        report = check_env_contract("B=x\nA=1 # type: int\n", {"Z": "1", "A": "abc"})
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                ("missing_required", "B"),
                ("type_mismatch", "A"),
                ("extra_undocumented", "Z"),
            ],
        )


class TestTypeMismatch(unittest.TestCase):
    def check(self, example: str, value: str) -> list[str]:
        report = check_env_contract(example, {"V": value})
        return [f.kind for f in report.findings if f.key == "V"]

    def test_int_accepts_signed_integers(self) -> None:
        for value in ["0", "42", "+7", "-3"]:
            with self.subTest(value=value):
                self.assertEqual(self.check("V=1 # type: int\n", value), [])

    def test_int_rejects_other_text(self) -> None:
        for value in ["4.2", "abc", "1e3", " 5x"]:
            with self.subTest(value=value):
                self.assertEqual(self.check("V=1 # type: int\n", value), ["type_mismatch"])

    def test_bool_accepts_known_words(self) -> None:
        for value in ["true", "False", "1", "0", "YES", "no", "on", "OFF"]:
            with self.subTest(value=value):
                self.assertEqual(self.check("V=1 # type: bool\n", value), [])

    def test_bool_rejects_other_text(self) -> None:
        for value in ["maybe", "2", "y"]:
            with self.subTest(value=value):
                self.assertEqual(self.check("V=1 # type: bool\n", value), ["type_mismatch"])

    def test_url_requires_scheme_and_host(self) -> None:
        self.assertEqual(self.check("V=x # type: url\n", "https://example.com/a"), [])
        for value in ["localhost", "example.com", "https://", "://x"]:
            with self.subTest(value=value):
                self.assertEqual(self.check("V=x # type: url\n", value), ["type_mismatch"])

    def test_unannotated_and_secret_accept_anything(self) -> None:
        self.assertEqual(self.check("V=x\n", "whatever 123"), [])
        self.assertEqual(self.check("V=x # type: secret\n", "whatever 123"), [])

    def test_mismatch_message_shows_plain_value_for_plain_key(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "eighty"})
        self.assertEqual(report.findings[0].message, "PORT=eighty is not a valid int")


class TestSecretMasking(unittest.TestCase):
    def test_is_sensitive_by_annotation_and_name(self) -> None:
        self.assertTrue(is_sensitive("ANYTHING", "secret"))
        self.assertTrue(is_sensitive("DB_PASSWORD"))
        self.assertTrue(is_sensitive("api_token"))
        self.assertTrue(is_sensitive("STRIPE_SECRET_NAME"))
        self.assertTrue(is_sensitive("SIGNING_KEY"))
        self.assertTrue(is_sensitive("CLIENT_CREDENTIALS"))
        self.assertTrue(is_sensitive("PRIVATE_URL"))
        self.assertFalse(is_sensitive("PORT", "int"))
        self.assertFalse(is_sensitive("APP_NAME"))

    def test_masked_value(self) -> None:
        self.assertEqual(masked_value("DB_PASSWORD", "hunter2"), MASK)
        self.assertEqual(masked_value("PORT", "8080"), "8080")
        self.assertEqual(masked_value("OPAQUE", "abc", "secret"), MASK)

    def test_sensitive_extra_value_is_masked(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "DB_PASSWORD": "hunter2"})
        self.assertEqual(report.findings[0].message, f"DB_PASSWORD={MASK} is set but not documented in .env.example")
        self.assertNotIn("hunter2", render_report(report))

    def test_sensitive_mismatch_is_masked(self) -> None:
        report = check_env_contract("API_KEY=x # type: int\n", {"API_KEY": "rawsecret"})
        self.assertEqual([f.kind for f in report.findings], ["type_mismatch"])
        self.assertNotIn("rawsecret", render_report(report))
        self.assertIn(MASK, report.findings[0].message)

    def test_secret_annotated_value_never_in_output(self) -> None:
        example = "SESSION=x # type: secret\nPORT=1 # type: int\n"
        report = check_env_contract(example, {"SESSION": "s3cr3t-value", "PORT": "nope", "EXTRA": "e"})
        rendered = render_report(report)
        self.assertNotIn("s3cr3t-value", rendered)
        self.assertIn("PORT=nope is not a valid int", rendered)

    def test_sensitive_url_mismatch_is_masked(self) -> None:
        report = check_env_contract("PRIVATE_URL=x # type: url\n", {"PRIVATE_URL": "postgres-user:pw"})
        self.assertEqual(report.findings[0].message, f"PRIVATE_URL={MASK} is not a valid url")
        self.assertNotIn("postgres-user", render_report(report))

    def test_export_with_extra_spaces_is_parsed(self) -> None:
        specs = parse_env_example("export    PORT=8080 # type: int\n")
        self.assertEqual([(s.name, s.type, s.line) for s in specs], [("PORT", "int", 1)])

    def test_masking_a_secret_with_bad_int_key_hides_value(self) -> None:
        report = check_env_contract("MONKEY=1 # type: int\n", {"MONKEY": "hunter9"})
        self.assertEqual(report.findings[0].message, f"MONKEY={MASK} is not a valid int")


class TestRenderAndInputs(unittest.TestCase):
    def test_render_lists_findings_in_order(self) -> None:
        report = check_env_contract("A=1\nB=2\n", {"C": "x"})
        self.assertEqual(
            render_report(report),
            "missing_required: A is required but missing or empty\n"
            "missing_required: B is required but missing or empty\n"
            "extra_undocumented: C=x is set but not documented in .env.example",
        )

    def test_report_type(self) -> None:
        self.assertIsInstance(check_env_contract("", {}), ContractReport)

    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("", ["A=1"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_text(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("", {1: "a"})  # type: ignore[dict-item]

    def test_findings_are_frozen(self) -> None:
        report = check_env_contract("A=1\n", {})
        with self.assertRaises(AttributeError):
            report.findings[0].key = "other"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
