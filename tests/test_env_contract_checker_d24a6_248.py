import unittest

from repo_ready.env_contract_checker_d24a6_248 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080  # type: int
DEBUG=false # type: bool, optional
DATABASE_URL='postgres://localhost/db' # type: url
SESSION_KEY=changeme  # type: secret
GREETING="hello # not a comment"
COLOR=blue#green
"""

RAW_SECRET = "hunter2-" + "s3cr3t"


def valid_env() -> dict[str, str]:
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "yes",
        "DATABASE_URL": "https://db.example.com:5432/app",
        "SESSION_KEY": RAW_SECRET,
        "GREETING": "hi",
        "COLOR": "red",
    }


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_KEY", "GREETING", "COLOR"],
        )

    def test_quoted_and_bare_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo app")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.specs["GREETING"].default, "hello # not a comment")
        self.assertEqual(self.specs["COLOR"].default, "blue#green")
        self.assertEqual(self.specs["PORT"].default, "8080")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SESSION_KEY": "secret",
                "GREETING": "str",
                "COLOR": "str",
            },
        )

    def test_optional_annotation_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_double_quoted_escapes(self) -> None:
        specs = parse_env_example('MSG="a\\nb \\"q\\""  # type: str\n')
        self.assertEqual(specs["MSG"].default, 'a\nb "q"')

    def test_empty_value(self) -> None:
        self.assertEqual(parse_env_example("EMPTY=\n")["EMPTY"].default, "")

    def test_spec_repr_hides_default(self) -> None:
        specs = parse_env_example(f"SESSION_KEY={RAW_SECRET}  # type: secret\n")
        self.assertNotIn(RAW_SECRET, repr(specs["SESSION_KEY"]))

    def test_malformed_lines_raise(self) -> None:
        for text in (
            "NO_EQUALS\n",
            "1BAD=x\n",
            "A=1\nA=2\n",
            "A=1 # type: float\n",
            'A="unterminated\n',
            "A='unterminated\n",
            'A="x" trailing\n',
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        diagnostics = check_env_contract(self.specs, valid_env())
        self.assertEqual(diagnostics, ())
        self.assertEqual(format_diagnostics(diagnostics), "OK")

    def test_optional_key_may_be_missing(self) -> None:
        env = valid_env()
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, env), ())

    def test_missing_required_key(self) -> None:
        env = valid_env()
        del env["PORT"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            (Diagnostic("missing", "PORT", "required key is not set"),),
        )

    def test_extra_undocumented_key(self) -> None:
        env = valid_env()
        env["EXTRA_FLAG"] = "plain-value"
        (diagnostic,) = check_env_contract(self.specs, env)
        self.assertEqual(diagnostic.code, "undocumented")
        self.assertEqual(diagnostic.key, "EXTRA_FLAG")
        self.assertEqual(diagnostic.value, MASK)

    def test_type_errors(self) -> None:
        cases = {
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "not a url",
            "SESSION_KEY": "",
        }
        for key, bad in cases.items():
            with self.subTest(key=key):
                env = valid_env()
                env[key] = bad
                (diagnostic,) = check_env_contract(self.specs, env)
                self.assertEqual(diagnostic.code, "type_mismatch")
                self.assertEqual(diagnostic.key, key)
                self.assertIn(f"expected {self.specs[key].type}", diagnostic.message)

    def test_non_sensitive_type_error_shows_value(self) -> None:
        env = valid_env()
        env["PORT"] = "eighty"
        (diagnostic,) = check_env_contract(self.specs, env)
        self.assertEqual(diagnostic.value, "'eighty'")
        self.assertEqual(str(diagnostic), "type_mismatch: PORT: expected int, got 'eighty'")

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for number in ("0", "-5", "+42"):
            for flag in ("TRUE", "off", "No", "1"):
                with self.subTest(number=number, flag=flag):
                    self.assertEqual(check_env_contract(specs, {"N": number, "B": flag}), ())

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, {**valid_env(), "PORT": 8080})

    def test_output_is_sorted_and_deterministic(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        env["ZETA"] = "z"
        env["ALPHA"] = "a"
        env["DEBUG"] = "maybe"
        first = check_env_contract(self.specs, env)
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual(
            [(d.code, d.key) for d in first],
            [
                ("undocumented", "ALPHA"),
                ("missing", "APP_NAME"),
                ("type_mismatch", "DEBUG"),
                ("missing", "PORT"),
                ("undocumented", "ZETA"),
            ],
        )

    def test_accepts_plain_spec_mapping(self) -> None:
        specs = {"PORT": EnvVarSpec("PORT", type="int")}
        self.assertEqual(check_env_contract(specs, {"PORT": "1"}), ())


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "STRIPE_API_KEY", "client_secret", "AWS_ACCESS_KEY_ID"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("SIGNING_MATERIAL=x # type: secret\nPORT=1 # type: int\n")
        self.assertTrue(specs["SIGNING_MATERIAL"].sensitive)
        # A secret-annotated value that fails nothing is not reported at all;
        # an undocumented copy of it is masked.
        diagnostics = check_env_contract(
            specs, {"SIGNING_MATERIAL": RAW_SECRET, "PORT": "1", "OTHER": RAW_SECRET}
        )
        self.assertNotIn(RAW_SECRET, format_diagnostics(diagnostics))
        self.assertNotIn(RAW_SECRET, repr(diagnostics))

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        specs = parse_env_example("DB_PASSWORD=1  # type: int\nAUTH_URL=x # type: url\n")
        diagnostics = check_env_contract(specs, {"DB_PASSWORD": RAW_SECRET, "AUTH_URL": RAW_SECRET})
        self.assertEqual([d.code for d in diagnostics], ["type_mismatch", "type_mismatch"])
        for diagnostic in diagnostics:
            self.assertEqual(diagnostic.value, MASK)
            self.assertIn(MASK, diagnostic.message)
        output = format_diagnostics(diagnostics)
        self.assertNotIn(RAW_SECRET, output)
        self.assertNotIn(RAW_SECRET, repr(diagnostics))

    def test_undocumented_values_never_appear(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\n")
        diagnostics = check_env_contract(specs, {"PORT": "1", "GITHUB_TOKEN": RAW_SECRET, "NOTE": RAW_SECRET})
        self.assertEqual([d.key for d in diagnostics], ["GITHUB_TOKEN", "NOTE"])
        self.assertNotIn(RAW_SECRET, format_diagnostics(diagnostics))
        self.assertNotIn(RAW_SECRET, repr(diagnostics))


if __name__ == "__main__":
    unittest.main()
