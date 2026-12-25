import unittest

from repo_ready.env_contract_checker_d24e1_360 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME="demo # not a comment"   # the service name
export PORT=8080  # type: int
DEBUG=false # type: bool, optional
DATABASE_URL='postgres://localhost/db' # type: url
SIGNING_KEY=changeme # type: secret
API_TOKEN=placeholder

ESCAPED="a \\"quoted\\" word\\n"
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "TRUE",
    "DATABASE_URL": "https://db.example.com:5432/app",
    "SIGNING_KEY": "hunter2",
    "API_TOKEN": "hunter2-token",
    "ESCAPED": "x",
}


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments_and_blanks(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "API_TOKEN", "ESCAPED"],
        )

    def test_quoted_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo # not a comment")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.specs["ESCAPED"].default, 'a "quoted" word\n')

    def test_type_annotations_and_optional(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SIGNING_KEY": "secret",
                "API_TOKEN": "str",
                "ESCAPED": "str",
            },
        )
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_bare_hash_starts_comment_only_at_start_or_after_space(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # type: str\n")
        self.assertEqual(specs["COLOR"].default, "")
        self.assertEqual(specs["TAG"].default, "a#b")

    def test_empty_value(self) -> None:
        self.assertEqual(parse_env_example("EMPTY=\n")["EMPTY"].default, "")

    def test_sensitive_specs(self) -> None:
        self.assertTrue(self.specs["SIGNING_KEY"].sensitive)
        self.assertTrue(self.specs["API_TOKEN"].sensitive)
        self.assertFalse(self.specs["PORT"].sensitive)

    def test_default_not_in_repr(self) -> None:
        self.assertNotIn("changeme", repr(self.specs["SIGNING_KEY"]))

    def test_malformed_lines_raise_without_content(self) -> None:
        cases = {
            "JUST_A_WORD_hunter2\n": "expected KEY=VALUE",
            "1BAD=hunter2\n": "invalid key name",
            'A="hunter2\n': "unterminated",
            'A="hunter2" trailing\n': "unexpected text",
            "A=hunter2 # type: float\n": "unknown type",
            "A=1\nA=hunter2\n": "duplicate key",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn("hunter2", str(caught.exception))


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        report = check_env_contract(self.specs, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.render(), "ok")

    def test_optional_key_may_be_absent(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k != "DEBUG"}
        self.assertTrue(check_env_contract(self.specs, env).ok)

    def test_missing_required_keys(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k not in ("PORT", "API_TOKEN")}
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [(MISSING, "API_TOKEN"), (MISSING, "PORT")],
        )

    def test_extra_keys(self) -> None:
        env = dict(VALID_ENV, ZED="1", EXTRA_PASSWORD="hunter2")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [(EXTRA, "EXTRA_PASSWORD"), (EXTRA, "ZED")],
        )
        self.assertNotIn("hunter2", report.render())

    def test_extra_keys_can_be_ignored(self) -> None:
        env = dict(VALID_ENV, PATH="/usr/bin")
        self.assertTrue(check_env_contract(self.specs, env, report_extra=False).ok)

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", DATABASE_URL="not a url", SIGNING_KEY="")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_KEY"),
            ],
        )
        messages = {d.key: d.message for d in report.diagnostics}
        self.assertEqual(messages["PORT"], "key 'PORT' expected int, got '80a'")
        self.assertIn("expected bool", messages["DEBUG"])
        self.assertIn("expected url", messages["DATABASE_URL"])

    def test_valid_type_values(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for env in (
            {"N": "-42", "B": "off", "U": "http://host"},
            {"N": "+7", "B": "Yes", "U": "redis://cache:6379/0"},
        ):
            with self.subTest(env=env):
                self.assertTrue(check_env_contract(specs, env).ok)

    def test_report_order_is_deterministic(self) -> None:
        env = {"ZED": "1", "PORT": "x", "AAA": "1"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        kinds = [d.kind for d in first.diagnostics]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING, EXTRA, TYPE_MISMATCH].index))

    def test_specs_mapping_can_be_built_directly(self) -> None:
        specs = {"PORT": EnvVarSpec("PORT", type="int")}
        report = check_env_contract(specs, {"PORT": "abc"})
        self.assertEqual(str(report.diagnostics[0]), "type_mismatch: key 'PORT' expected int, got 'abc'")


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_TOKEN", "apikey", "AWS_SECRET_ACCESS_KEY", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DATABASE_URL", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_values_are_masked(self) -> None:
        raw = "hunter2-" + "x" * 8
        specs = parse_env_example(
            "DB_PASSWORD=x # type: int\nAUTH_CALLBACK=x # type: url\nPLAIN=1 # type: int\n"
        )
        report = check_env_contract(specs, {"DB_PASSWORD": raw, "AUTH_CALLBACK": raw, "PLAIN": "nope"})
        rendered = report.render()
        self.assertNotIn(raw, rendered)
        self.assertEqual(rendered.count(MASK), 2)
        self.assertIn("'nope'", rendered)
        for diagnostic in report.diagnostics:
            self.assertNotIn(raw, repr(diagnostic))

    def test_secret_annotated_values_are_masked(self) -> None:
        specs = parse_env_example("SIGNING_SEED=x # type: secret\n")
        report = check_env_contract(specs, {"SIGNING_SEED": ""})
        self.assertEqual(
            report.render(), f"type_mismatch: key 'SIGNING_SEED' expected secret, got {MASK}"
        )

    def test_mask_is_independent_of_value(self) -> None:
        specs = parse_env_example("API_TOKEN=x # type: int\n")
        short = check_env_contract(specs, {"API_TOKEN": "a"}).render()
        long = check_env_contract(specs, {"API_TOKEN": "hunter2" * 10}).render()
        self.assertEqual(short, long)


if __name__ == "__main__":
    unittest.main()
