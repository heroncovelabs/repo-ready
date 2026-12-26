import os
import pathlib
import tempfile
import unittest

from repo_ready.env_contract_checker_d25o6b_093 import (
    DEFAULT_TYPE,
    EXTRA,
    KINDS,
    MASK,
    MISSING,
    TYPE_ANNOTATIONS,
    TYPE_MISMATCH,
    ContractFinding,
    ContractResult,
    EnvExampleError,
    EnvSpec,
    is_sensitive,
    mask_value,
    parse_env_example,
    parse_env_example_file,
    render_report,
    validate_env_contract,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://db.internal/app # type: url
export PORT="8080" # type: int
DEBUG=false # type: bool
APP_NAME="Repo Ready"
API_TOKEN= # type: secret
"""

GOOD_ENV = {
    "DATABASE_URL": "https://db.example.com/app",
    "PORT": "9000",
    "DEBUG": "YES",
    "APP_NAME": "My App",
    "API_TOKEN": "s3cr3t-value",
}


def kinds(result: ContractResult) -> list[str]:
    return [finding.kind for finding in result.findings]


class TestConstants(unittest.TestCase):
    def test_annotations_and_kinds(self) -> None:
        self.assertEqual(TYPE_ANNOTATIONS, ("int", "bool", "url", "secret"))
        self.assertEqual(KINDS, (MISSING, TYPE_MISMATCH, EXTRA))
        self.assertEqual(DEFAULT_TYPE, "str")

    def test_mask_is_not_empty(self) -> None:
        self.assertTrue(MASK)


class TestParseTemplate(unittest.TestCase):
    def test_parses_names_types_and_lines(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            specs,
            (
                EnvSpec("DATABASE_URL", "url", 2),
                EnvSpec("PORT", "int", 3),
                EnvSpec("DEBUG", "bool", 4),
                EnvSpec("APP_NAME", "str", 5),
                EnvSpec("API_TOKEN", "secret", 6),
            ),
        )

    def test_empty_and_comment_only_templates(self) -> None:
        self.assertEqual(parse_env_example(""), ())
        self.assertEqual(parse_env_example("# nothing\n\n   \n"), ())

    def test_bom_and_crlf_are_tolerated(self) -> None:
        specs = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual([spec.name for spec in specs], ["A", "B"])

    def test_single_quoted_value_keeps_hash(self) -> None:
        specs = parse_env_example("TOKEN='abc # type: int'\n")
        self.assertEqual(specs, (EnvSpec("TOKEN", "str", 1),))

    def test_double_quote_escapes(self) -> None:
        # The quoted value is ignored for typing; only the annotation matters.
        specs = parse_env_example('A="say \\"hi\\"" # type: url\n')
        self.assertEqual(specs, (EnvSpec("A", "url", 1),))

    def test_hash_without_space_is_not_a_comment(self) -> None:
        specs = parse_env_example("A=80#type: int\n")
        self.assertEqual(specs, (EnvSpec("A", "str", 1),))

    def test_annotation_with_extra_spacing(self) -> None:
        specs = parse_env_example("A=1 #type:    int\n")
        self.assertEqual(specs, (EnvSpec("A", "int", 1),))

    def test_malformed_line_reports_line_number(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("OK=1\nnot an assignment\n")
        self.assertIn("line 2", str(ctx.exception))

    def test_invalid_name_is_malformed(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("1BAD=x\n")

    def test_unterminated_quote(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example('A="open\n')
        self.assertIn("line 1", str(ctx.exception))

    def test_text_after_closing_quote(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("A='a' b\n")

    def test_unknown_annotation(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("A=1 # type: float\n")
        self.assertIn("line 1", str(ctx.exception))

    def test_duplicate_key(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("A=1\nB=2\nA=3\n")
        self.assertIn("line 3", str(ctx.exception))

    def test_non_string_template(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_spec_is_frozen(self) -> None:
        spec = EnvSpec("A", "str", 1)
        with self.assertRaises(AttributeError):
            spec.name = "B"  # type: ignore[misc]


class TestParseFile(unittest.TestCase):
    def test_reads_file_at_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(EXAMPLE)
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))
            self.assertEqual(parse_env_example_file(pathlib.Path(path)), parse_env_example(EXAMPLE))

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_env_example_file(os.path.join(tmp, "absent.env"))

    def test_malformed_file_raises_parse_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("bad line\n")
            with self.assertRaises(EnvExampleError):
                parse_env_example_file(path)

    def test_path_must_be_path_like(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]


class TestSensitivity(unittest.TestCase):
    def test_secret_type_is_sensitive(self) -> None:
        self.assertTrue(is_sensitive("ANYTHING", "secret"))

    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "api_key", "APIKEY", "AUTH_HEADER", "PRIVATE_KEY", "SESSION_TOKEN"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))

    def test_ordinary_names_are_not_sensitive(self) -> None:
        for name in ["PORT", "APP_NAME", "DEBUG"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "abc"), MASK)
        self.assertEqual(mask_value("PORT", "8080"), "'8080'")
        self.assertEqual(mask_value("NOTE", "x", "secret"), MASK)


class TestValidConfig(unittest.TestCase):
    def test_matching_environment_is_ok(self) -> None:
        result = validate_env_contract(EXAMPLE, GOOD_ENV)
        self.assertEqual(result.findings, ())
        self.assertTrue(result.ok)
        self.assertEqual(render_report(result), "environment matches .env.example")

    def test_empty_template_accepts_empty_environment(self) -> None:
        result = validate_env_contract("", {})
        self.assertTrue(result.ok)

    def test_integer_forms(self) -> None:
        for value in ["0", "-42", "+7", "0012"]:
            with self.subTest(value=value):
                result = validate_env_contract("N=1 # type: int\n", {"N": value})
                self.assertTrue(result.ok)

    def test_boolean_forms(self) -> None:
        for value in ["true", "FALSE", "yes", "No", "on", "OFF", "1", "0"]:
            with self.subTest(value=value):
                result = validate_env_contract("B=x # type: bool\n", {"B": value})
                self.assertTrue(result.ok)

    def test_url_requires_scheme_and_host(self) -> None:
        result = validate_env_contract("U=x # type: url\n", {"U": "redis://cache:6379/0"})
        self.assertTrue(result.ok)

    def test_candidate_is_not_modified(self) -> None:
        candidate = dict(GOOD_ENV)
        validate_env_contract(EXAMPLE, candidate)
        self.assertEqual(candidate, GOOD_ENV)


class TestMissingKeys(unittest.TestCase):
    def test_missing_key_is_reported(self) -> None:
        env = dict(GOOD_ENV)
        del env["PORT"]
        result = validate_env_contract(EXAMPLE, env)
        self.assertEqual(
            result.findings,
            (ContractFinding(MISSING, "PORT", "PORT is required but not set in the environment"),),
        )
        self.assertFalse(result.ok)

    def test_empty_value_counts_as_missing(self) -> None:
        env = dict(GOOD_ENV, APP_NAME="")
        result = validate_env_contract(EXAMPLE, env)
        self.assertEqual(kinds(result), [MISSING])
        self.assertEqual(result.findings[0].name, "APP_NAME")

    def test_all_missing_sorted_by_name(self) -> None:
        result = validate_env_contract("B=1\nA=1\n", {})
        self.assertEqual([f.name for f in result.findings], ["A", "B"])
        self.assertEqual(kinds(result), [MISSING, MISSING])

    def test_missing_secret_is_reported_by_name_only(self) -> None:
        result = validate_env_contract("API_TOKEN= # type: secret\n", {})
        self.assertEqual(result.findings[0].message, "API_TOKEN is required but not set in the environment")


class TestExtraKeys(unittest.TestCase):
    def test_undocumented_key_is_extra(self) -> None:
        env = dict(GOOD_ENV, ZZ_EXTRA="1")
        result = validate_env_contract(EXAMPLE, env)
        self.assertEqual(
            result.findings,
            (ContractFinding(EXTRA, "ZZ_EXTRA", "ZZ_EXTRA is set but not documented in .env.example"),),
        )
        self.assertFalse(result.ok)

    def test_extra_and_missing_order(self) -> None:
        result = validate_env_contract("A=1\n", {"Z": "x", "Y": "y"})
        self.assertEqual(
            [(f.kind, f.name) for f in result.findings],
            [(MISSING, "A"), (EXTRA, "Y"), (EXTRA, "Z")],
        )

    def test_extra_sensitive_value_is_not_echoed(self) -> None:
        result = validate_env_contract("", {"DB_PASSWORD": "hunter2-xyz"})
        self.assertEqual(kinds(result), [EXTRA])
        self.assertNotIn("hunter2-xyz", render_report(result))


class TestTypeErrors(unittest.TestCase):
    def test_bad_int(self) -> None:
        result = validate_env_contract("PORT=1 # type: int\n", {"PORT": "4.2"})
        self.assertEqual(
            result.findings,
            (ContractFinding(TYPE_MISMATCH, "PORT", "PORT value '4.2' is not a valid int"),),
        )

    def test_bad_bool(self) -> None:
        result = validate_env_contract("B=x # type: bool\n", {"B": "maybe"})
        self.assertEqual(kinds(result), [TYPE_MISMATCH])

    def test_bad_url(self) -> None:
        for value in ["localhost:8080", "//host/path", "https://"]:
            with self.subTest(value=value):
                result = validate_env_contract("U=x # type: url\n", {"U": value})
                self.assertEqual(kinds(result), [TYPE_MISMATCH])

    def test_mismatched_secret_is_masked(self) -> None:
        result = validate_env_contract("K=x # type: secret\n", {"K": "plain"})
        self.assertEqual(kinds(result), [])
        result = validate_env_contract("PASSWORD_RETRIES=1 # type: int\n", {"PASSWORD_RETRIES": "s3cret"})
        self.assertEqual(kinds(result), [TYPE_MISMATCH])
        self.assertNotIn("s3cret", result.findings[0].message)
        self.assertIn(MASK, result.findings[0].message)

    def test_findings_sorted_by_kind(self) -> None:
        template = "A=1 # type: int\nB=x\n"
        result = validate_env_contract(template, {"A": "z", "Q": "1"})
        self.assertEqual(
            [(f.kind, f.name) for f in result.findings],
            [(MISSING, "B"), (TYPE_MISMATCH, "A"), (EXTRA, "Q")],
        )


class TestSecretMasking(unittest.TestCase):
    def test_no_raw_secret_in_any_output(self) -> None:
        template = "DB_PASSWORD=x\nAPI_TOKEN= # type: secret\nPASSWORD_RETRIES=1 # type: int\n"
        env = {
            "DB_PASSWORD": "",
            "API_TOKEN": "tok-raw-111",
            "PASSWORD_RETRIES": "pw-raw-222",
            "EXTRA_SECRET": "ext-raw-333",
        }
        result = validate_env_contract(template, env)
        report = render_report(result)
        for raw in ["tok-raw-111", "pw-raw-222", "ext-raw-333"]:
            with self.subTest(raw=raw):
                self.assertNotIn(raw, report)
                for finding in result.findings:
                    self.assertNotIn(raw, finding.message)

    def test_sensitive_name_type_mismatch_masked(self) -> None:
        result = validate_env_contract("AUTH_PORT=1 # type: int\n", {"AUTH_PORT": "leak-me"})
        self.assertEqual(kinds(result), [TYPE_MISMATCH])
        self.assertNotIn("leak-me", result.findings[0].message)

    def test_non_sensitive_value_is_shown(self) -> None:
        result = validate_env_contract("PORT=1 # type: int\n", {"PORT": "bad"})
        self.assertIn("'bad'", result.findings[0].message)


class TestInputValidation(unittest.TestCase):
    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            validate_env_contract("A=1", ["A"])  # type: ignore[arg-type]

    def test_candidate_must_hold_strings(self) -> None:
        with self.assertRaises(TypeError):
            validate_env_contract("A=1", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            validate_env_contract("A=1", {1: "x"})  # type: ignore[dict-item]

    def test_template_errors_propagate(self) -> None:
        with self.assertRaises(EnvExampleError):
            validate_env_contract("A=\"x\n", {})

    def test_result_is_frozen(self) -> None:
        result = validate_env_contract("", {})
        with self.assertRaises(AttributeError):
            result.findings = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
