import unittest

from repo_ready.env_contract_checker_d26o8a_154 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # display name
PORT=8080  # type: int
DEBUG=false # type: bool, optional
DATABASE_URL='postgres://localhost/db' # type: url
SESSION_KEY= # type: secret
API_TOKEN=changeme
GREETING="say \\"hi\\" # not a comment"
COLOR=blue#green
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/x",
    "SESSION_KEY": "hunter2",
    "API_TOKEN": "hunter2-token",
    "GREETING": "hello",
    "COLOR": "red",
}


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}

    def test_keys_in_file_order(self) -> None:
        names = [spec.name for spec in parse_env_example(EXAMPLE)]
        self.assertEqual(
            names,
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_KEY",
             "API_TOKEN", "GREETING", "COLOR"],
        )

    def test_quoted_values_and_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo app")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.specs["GREETING"].default, 'say "hi" # not a comment')
        self.assertEqual(self.specs["COLOR"].default, "blue#green")
        self.assertEqual(self.specs["SESSION_KEY"].default, "")

    def test_type_annotations_and_optional(self) -> None:
        self.assertEqual(self.specs["PORT"].type, "int")
        self.assertEqual(self.specs["DEBUG"].type, "bool")
        self.assertEqual(self.specs["DATABASE_URL"].type, "url")
        self.assertEqual(self.specs["SESSION_KEY"].type, "secret")
        self.assertIsNone(self.specs["APP_NAME"].type)
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float")

    def test_malformed_lines_rejected(self) -> None:
        for text in ("NOT A PAIR", "1BAD=x", "A='open", 'A="x" trailing', "A=1\nA=2"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_default_not_in_repr(self) -> None:
        spec = parse_env_example("DB_PASSWORD=hunter2")[0]
        self.assertNotIn("hunter2", repr(spec))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.format(), "env contract: OK")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "DEBUG"}
        self.assertTrue(check_env_contract(self.specs, candidate).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "API_TOKEN")}
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in report.diagnostics],
            [("missing", "API_TOKEN"), ("missing", "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2")
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in report.diagnostics],
            [("extra", "ALPHA"), ("extra", "ZETA")],
        )
        self.assertTrue(check_env_contract(self.specs, candidate, allow_extra=True).ok)

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID, PORT="80a", DEBUG="maybe", DATABASE_URL="not a url", SESSION_KEY=""
        )
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.code, d.key, d.expected_type) for d in report.diagnostics],
            [
                ("type_mismatch", "DATABASE_URL", "url"),
                ("type_mismatch", "DEBUG", "bool"),
                ("type_mismatch", "PORT", "int"),
                ("type_mismatch", "SESSION_KEY", "secret"),
            ],
        )
        port = report.diagnostics[2]
        self.assertEqual(port.message, "PORT: expected int, got '80a'")

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=x # type: bool")
        for n in ("0", "-12", "+3"):
            for b in ("TRUE", "no", "1", "Off"):
                with self.subTest(n=n, b=b):
                    self.assertTrue(check_env_contract(specs, {"N": n, "B": b}).ok)

    def test_deterministic_output(self) -> None:
        candidate = {"EXTRA": "x", "PORT": "x"}
        first = check_env_contract(self.specs, candidate).format()
        reordered = dict(reversed(candidate.items()))
        second = check_env_contract(list(reversed(self.specs)), reordered).format()
        self.assertEqual(first, second)


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_TOKEN", "STRIPE_API_KEY", "client_secret", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DATABASE_URL", "KEYBOARD_LAYOUT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_and_sensitive_values_masked(self) -> None:
        raw_secret = "hunter2-raw-value"
        specs = [
            EnvVarSpec("SIGNING_SEED", "", type="secret"),
            EnvVarSpec("DB_PASSWORD", "", type="int"),
            EnvVarSpec("API_TOKEN", "", type="url"),
        ]
        candidate = {
            "SIGNING_SEED": "",
            "DB_PASSWORD": raw_secret,
            "API_TOKEN": raw_secret + "-x",
            "UNDOCUMENTED_SECRET": raw_secret + "-y",
        }
        report = check_env_contract(specs, candidate)
        self.assertEqual(len(report.diagnostics), 4)
        rendered = report.format() + repr(report)
        self.assertNotIn(raw_secret, rendered)
        for diagnostic in report.diagnostics:
            if diagnostic.code == "type_mismatch":
                self.assertEqual(diagnostic.value, MASK)
                self.assertIn(MASK, diagnostic.message)
            else:
                self.assertIsNone(diagnostic.value)

    def test_non_sensitive_value_shown(self) -> None:
        report = check_env_contract([EnvVarSpec("PORT", "", type="int")], {"PORT": "abc"})
        self.assertEqual(report.diagnostics[0].value, "'abc'")


if __name__ == "__main__":
    unittest.main()
