import textwrap
import unittest

from repo_ready.env_contract_checker_d26o7b_181 import (
    MASK,
    EnvDiagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive,
    mask_value,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Service configuration
    PORT=8080            # type: int
    DEBUG=false          # type: bool optional
    export BASE_URL="https://example.test/#anchor"  # type: url
    API_TOKEN='change-me' # type: secret
    DB_PASSWORD=
    GREETING=hello world # free text

    """
)

SECRET = "hunter2"


def valid_env():
    return {
        "PORT": "9000",
        "DEBUG": "true",
        "BASE_URL": "https://service.test",
        "API_TOKEN": SECRET,
        "DB_PASSWORD": SECRET,
        "GREETING": "hi",
    }


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_order_skipping_comments_and_blanks(self):
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["PORT", "DEBUG", "BASE_URL", "API_TOKEN", "DB_PASSWORD", "GREETING"],
        )

    def test_type_annotations(self):
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["BASE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].type, "str")
        self.assertEqual(specs["GREETING"].type, "str")

    def test_required_and_optional(self):
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["DEBUG"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertTrue(specs["DB_PASSWORD"].required)

    def test_quoted_and_bare_values(self):
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["BASE_URL"].example, "https://example.test/#anchor")
        self.assertEqual(specs["API_TOKEN"].example, "change-me")
        self.assertEqual(specs["DB_PASSWORD"].example, "")
        self.assertEqual(specs["GREETING"].example, "hello world")
        self.assertEqual(
            specs["PORT"], EnvVarSpec("PORT", type="int", required=True, example="8080", line=2)
        )

    def test_secret_flag_from_annotation(self):
        specs = parse_env_example("PIN=0000 # type: int secret\nAPI_TOKEN=x # type: secret\nPORT=1\n")
        self.assertEqual((specs["PIN"].type, specs["PIN"].secret), ("int", True))
        self.assertEqual((specs["API_TOKEN"].type, specs["API_TOKEN"].secret), ("secret", True))
        self.assertFalse(specs["PORT"].secret)

    def test_double_quote_escapes_and_literal_single_quotes(self):
        specs = parse_env_example('A="say \\"hi\\" # not a comment"\nB=\'x\\n#y\'\n')
        self.assertEqual(specs["A"].example, 'say "hi" # not a comment')
        self.assertEqual(specs["B"].example, "x\\n#y")

    def test_hash_without_preceding_space_is_part_of_bare_value(self):
        specs = parse_env_example("COLOR=\"#fff\"\nTAG=a#b # type: int\nEMPTY=# type: url\n")
        self.assertEqual(specs["COLOR"].example, "#fff")
        self.assertEqual(specs["TAG"].example, "a#b")
        self.assertEqual((specs["EMPTY"].example, specs["EMPTY"].type), ("", "url"))
        self.assertEqual(specs["TAG"].type, "int")

    def test_malformed_lines_raise_with_line_number(self):
        cases = {
            "OK=1\nNOEQUALS\n": "line 2",
            "1BAD=x\n": "invalid key",
            'A="open\n': "unterminated",
            "A=1 # type: float\n": "unknown type",
            "A=1\nA=2\n": "duplicate key",
            'A="x" trailing\n': "unexpected text",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, fragment):
                    parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self):
        self.assertEqual(check_env_contract(self.specs, valid_env()), [])
        self.assertEqual(format_diagnostics([]), "env contract OK")

    def test_optional_key_may_be_absent(self):
        env = valid_env()
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self):
        env = valid_env()
        del env["PORT"]
        del env["API_TOKEN"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                EnvDiagnostic("missing", "API_TOKEN", "API_TOKEN: required key is missing"),
                EnvDiagnostic("missing", "PORT", "PORT: required key is missing"),
            ],
        )

    def test_extra_undocumented_keys(self):
        env = valid_env()
        env["UNDOCUMENTED"] = "visible"
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            diagnostics,
            [
                EnvDiagnostic(
                    "extra", "UNDOCUMENTED", "UNDOCUMENTED: undocumented key (value 'visible')"
                )
            ],
        )
        self.assertEqual(check_env_contract(self.specs, env, allow_extra=True), [])

    def test_type_mismatches(self):
        env = valid_env()
        env["PORT"] = "eighty"
        env["DEBUG"] = "maybe"
        env["BASE_URL"] = "not a url"
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([d.kind for d in diagnostics], ["type_mismatch"] * 3)
        self.assertEqual([d.key for d in diagnostics], ["BASE_URL", "DEBUG", "PORT"])
        self.assertEqual(diagnostics[2].message, "PORT: expected int, got 'eighty'")

    def test_accepted_type_values(self):
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for value in ("0", "-3", "+42"):
            self.assertEqual(check_env_contract(specs, {"N": value, "B": "yes", "U": "redis://h:6379"}), [])
        for value in ("TRUE", "off", "No", "1"):
            self.assertEqual(check_env_contract(specs, {"N": "1", "B": value, "U": "http://h"}), [])
        bad = check_env_contract(specs, {"N": "1.5", "B": "2", "U": "/relative/path"})
        self.assertEqual(sorted(d.key for d in bad), ["B", "N", "U"])

    def test_diagnostics_are_deterministic_and_ordered_by_kind(self):
        env = valid_env()
        del env["GREETING"]
        env["PORT"] = "x"
        env["ZED"] = "1"
        env["ALPHA"] = "2"
        first = check_env_contract(self.specs, env)
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual(
            [(d.kind, d.key) for d in first],
            [("missing", "GREETING"), ("extra", "ALPHA"), ("extra", "ZED"), ("type_mismatch", "PORT")],
        )


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self):
        for name in ("API_TOKEN", "DB_PASSWORD", "AWS_SECRET_ACCESS_KEY", "privateKey", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        for name in ("PORT", "MONKEY_COUNT", "BASE_URL", "PASSAGE"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))

    def test_secret_annotation_makes_any_name_sensitive(self):
        spec = EnvVarSpec("SESSION_SALT", type="secret")
        self.assertTrue(is_sensitive("SESSION_SALT", spec))
        self.assertEqual(mask_value("SESSION_SALT", SECRET, spec), MASK)
        self.assertEqual(mask_value("PORT", "80"), "'80'")

    def test_secret_type_accepts_any_value(self):
        specs = parse_env_example("SESSION_SALT= # type: secret\n")
        self.assertEqual(check_env_contract(specs, {"SESSION_SALT": SECRET}), [])

    def test_secret_annotated_type_mismatch_is_masked(self):
        specs = parse_env_example("PIN=0000 # type: int secret\nCOUNT=0 # type: int\n")
        diagnostics = check_env_contract(specs, {"PIN": SECRET, "COUNT": "many"})
        self.assertEqual(
            [d.message for d in diagnostics],
            ["COUNT: expected int, got 'many'", "PIN: expected int, got ***"],
        )
        self.assertNotIn(SECRET, format_diagnostics(diagnostics))

    def test_sensitive_named_type_mismatch_is_masked(self):
        specs = parse_env_example("DB_PASSWORD=0 # type: int\nAPI_TOKEN=x # type: url\n")
        raw_token = "ghp" + "_" + "notreal" * 3
        diagnostics = check_env_contract(specs, {"DB_PASSWORD": SECRET, "API_TOKEN": raw_token})
        self.assertEqual(len(diagnostics), 2)
        report = format_diagnostics(diagnostics)
        self.assertNotIn(SECRET, report)
        self.assertNotIn(raw_token, report)
        self.assertIn("DB_PASSWORD: expected int, got ***", report)
        self.assertIn("API_TOKEN: expected url, got ***", report)

    def test_extra_sensitive_key_is_masked(self):
        specs = parse_env_example("PORT=1 # type: int\n")
        diagnostics = check_env_contract(specs, {"PORT": "1", "STRIPE_SECRET": SECRET, "MODE": "dev"})
        report = format_diagnostics(diagnostics)
        self.assertNotIn(SECRET, report)
        self.assertIn("[extra] STRIPE_SECRET: undocumented key (value ***)", report)
        self.assertIn("[extra] MODE: undocumented key (value 'dev')", report)

    def test_mask_does_not_leak_length(self):
        self.assertEqual(mask_value("TOKEN", "a"), mask_value("TOKEN", "a" * 64))

    def test_no_raw_secret_in_any_diagnostic_field(self):
        specs = parse_env_example(
            "SALT_PIN=0 # type: int secret\nDB_PASSWORD=0 # type: int\nHOOK_TOKEN=x # type: url\n"
        )
        env = {"SALT_PIN": SECRET, "DB_PASSWORD": SECRET, "HOOK_TOKEN": SECRET, "EXTRA_KEY": SECRET}
        diagnostics = check_env_contract(specs, env)
        self.assertEqual(len(diagnostics), 4)
        for diagnostic in diagnostics:
            self.assertNotIn(SECRET, repr(diagnostic))
        self.assertNotIn(SECRET, format_diagnostics(diagnostics))


if __name__ == "__main__":
    unittest.main()
