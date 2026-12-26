import unittest

from repo_ready.env_contract_checker_d26o7c_193 import (
    MASK,
    EnvDiagnostic,
    check_env_contract,
    format_diagnostics,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export PORT=8080            # type: int
DEBUG="false"               # type: bool, optional
DATABASE_URL=               # type: url
API_TOKEN=''                # type: secret
GREETING="hello # world"    # plain string
NAME=demo # a comment
"""

VALID = {
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "API_TOKEN": "hunter2",
    "GREETING": "hi",
    "NAME": "svc",
}


class TestParse(unittest.TestCase):
    def test_parses_keys_types_and_defaults(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "GREETING", "NAME"],
        )
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["PORT"].line, 2)
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertFalse(specs["DEBUG"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].default, "")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["GREETING"].default, "hello # world")
        self.assertEqual(specs["GREETING"].type, "str")
        self.assertEqual(specs["NAME"].default, "demo")

    def test_hash_inside_unquoted_value_is_kept(self) -> None:
        specs = parse_env_example("TAG=a#b # type: int\nEMPTY=# type: url\n")
        self.assertEqual(specs["TAG"].default, "a#b")
        self.assertEqual(specs["TAG"].type, "int")
        self.assertEqual(specs["EMPTY"].default, "")
        self.assertEqual(specs["EMPTY"].type, "url")

    def test_single_quoted_value(self) -> None:
        specs = parse_env_example("MSG='it is # fine'  # type: str\n")
        self.assertEqual(specs["MSG"].default, "it is # fine")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example("PORT=1 # type: float\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key PORT"):
            parse_env_example("PORT=1\nPORT=2\n")

    def test_malformed_lines_raise(self) -> None:
        for text in ("JUST_A_KEY\n", "1BAD=x\n", 'Q="open\n', 'Q="a" b\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_secret_default_not_in_repr(self) -> None:
        specs = parse_env_example("API_TOKEN=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(specs))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID), [])
        self.assertEqual(format_diagnostics([]), "OK")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, candidate), [])

    def test_missing_required_key(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["API_TOKEN"]
        self.assertEqual(
            check_env_contract(self.specs, candidate),
            [
                EnvDiagnostic("missing", "API_TOKEN", "required key is not set"),
                EnvDiagnostic("missing", "PORT", "required key is not set"),
            ],
        )

    def test_extra_key_is_reported_without_value(self) -> None:
        candidate = dict(VALID, UNDOCUMENTED="plain-extra-value")
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [("extra", "UNDOCUMENTED")])
        self.assertNotIn("plain-extra-value", format_diagnostics(diagnostics))

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url"
        )
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        self.assertEqual(diagnostics[2].message, "expected int, got 'eighty'")

    def test_valid_type_variants(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=1 # type: bool\nU= # type: url\n")
        for candidate in (
            {"N": "-12", "B": "TRUE", "U": "https://example.com"},
            {"N": "+3", "B": "off", "U": "redis://cache:6379/0"},
        ):
            with self.subTest(candidate=candidate):
                self.assertEqual(check_env_contract(specs, candidate), [])

    def test_output_is_deterministic(self) -> None:
        candidate = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(self.specs, candidate)
        second = check_env_contract(self.specs, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual([d.key for d in first][:2], ["AAA", "API_TOKEN"])

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID, PORT=8080))


class TestMasking(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("SIGNING_SALT= # type: int, secret\n")
        self.assertTrue(specs["SIGNING_SALT"].secret)
        diagnostics = check_env_contract(specs, {"SIGNING_SALT": raw})
        self.assertEqual(diagnostics[0].message, f"expected int, got {MASK}")
        self.assertNotIn(raw, format_diagnostics(diagnostics))

    def test_blank_secret_is_a_mismatch_and_masked(self) -> None:
        specs = parse_env_example("SIGNING_SALT=changeme # type: secret\n")
        self.assertEqual(check_env_contract(specs, {"SIGNING_SALT": "hunter2"}), [])
        diagnostics = check_env_contract(specs, {"SIGNING_SALT": "  "})
        self.assertEqual(
            diagnostics, [EnvDiagnostic("type_mismatch", "SIGNING_SALT", f"expected secret, got {MASK}")]
        )

    def test_unannotated_value_is_shown(self) -> None:
        specs = parse_env_example("WORKERS=4 # type: int\n")
        diagnostics = check_env_contract(specs, {"WORKERS": "four"})
        self.assertEqual(diagnostics[0].message, "expected int, got 'four'")

    def test_sensitive_name_value_is_masked(self) -> None:
        raw = "sk_" + "live" + "_x" * 6
        specs = parse_env_example(
            "DB_PASSWORD= # type: int\nGITHUB_TOKEN= # type: url\nSTRIPE_API_KEY= # type: bool\n"
        )
        candidate = {"DB_PASSWORD": raw, "GITHUB_TOKEN": raw, "STRIPE_API_KEY": raw}
        diagnostics = check_env_contract(specs, candidate)
        self.assertEqual(len(diagnostics), 3)
        output = format_diagnostics(diagnostics)
        self.assertNotIn(raw, output)
        self.assertNotIn(raw, repr(diagnostics))
        for diagnostic in diagnostics:
            self.assertIn(MASK, diagnostic.message)

    def test_extra_sensitive_key_value_never_shown(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_contract({}, {"AWS_SECRET_ACCESS_KEY": raw})
        self.assertEqual(diagnostics[0].kind, "extra")
        self.assertNotIn(raw, format_diagnostics(diagnostics))


if __name__ == "__main__":
    unittest.main()
