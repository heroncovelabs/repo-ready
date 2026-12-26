import os
import tempfile
import unittest

from repo_ready.env_contract_checker_d26o8a_006 import (
    MASK,
    Diagnostic,
    EnvSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # type: int
DEBUG="false" # type: bool, optional
DATABASE_URL='postgres://localhost/db'  # type: url
SIGNING_KEY=  # type: secret
DB_PASSWORD=changeme # optional

GREETING="hello # not a comment"
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com:5432/app",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "swordfish",
    "GREETING": "hi",
}


class ParseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}

    def test_keys_in_file_order(self) -> None:
        names = [spec.name for spec in parse_env_example(EXAMPLE)]
        self.assertEqual(
            names,
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "DB_PASSWORD", "GREETING"],
        )

    def test_types_and_optional_annotations(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].type, "str")
        self.assertEqual(self.specs["PORT"].type, "int")
        self.assertEqual(self.specs["DEBUG"].type, "bool")
        self.assertEqual(self.specs["DATABASE_URL"].type, "url")
        self.assertEqual(self.specs["SIGNING_KEY"].type, "secret")
        self.assertTrue(self.specs["PORT"].required)
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertFalse(self.specs["DB_PASSWORD"].required)

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo")
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["DEBUG"].default, "false")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.specs["SIGNING_KEY"].default, "")
        self.assertEqual(self.specs["GREETING"].default, "hello # not a comment")

    def test_double_quote_escapes(self) -> None:
        (spec,) = parse_env_example('MSG="a \\"b\\"\\nc"\n')
        self.assertEqual(spec.default, 'a "b"\nc')

    def test_single_quotes_are_literal(self) -> None:
        (spec,) = parse_env_example("MSG='a\\nb' # type: str\n")
        self.assertEqual(spec.default, "a\\nb")

    def test_hash_without_space_is_part_of_value(self) -> None:
        (spec,) = parse_env_example("COLOR=#fff\n")
        self.assertEqual(spec.default, "#fff")

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["GREETING"].line, 9)

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type"):
            parse_env_example("PORT=1 # type: float\n")

    def test_malformed_line_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot an entry\n")
        with self.assertRaises(ValueError):
            parse_env_example("1BAD=x\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_raises_without_echoing_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_spec_repr_hides_default(self) -> None:
        (spec,) = parse_env_example("API_TOKEN=hunter2\n")
        self.assertNotIn("hunter2", repr(spec))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(EXAMPLE)
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])

    def test_optional_keys_may_be_absent(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k not in ("DEBUG", "DB_PASSWORD")}
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k not in ("PORT", "SIGNING_KEY")}
        result = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.code, d.key) for d in result],
            [("missing", "PORT"), ("missing", "SIGNING_KEY")],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZZZ="1", AAA_TOKEN="hunter2")
        result = check_env_contract(self.specs, env)
        self.assertEqual([(d.code, d.key) for d in result], [("extra", "AAA_TOKEN"), ("extra", "ZZZ")])
        self.assertNotIn("hunter2", format_diagnostics(result))

    def test_type_mismatches(self) -> None:
        env = dict(
            VALID_ENV,
            PORT="eighty",
            DEBUG="maybe",
            DATABASE_URL="not a url",
            SIGNING_KEY="",
        )
        result = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.code, d.key) for d in result],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SIGNING_KEY"),
            ],
        )
        port = next(d for d in result if d.key == "PORT")
        self.assertEqual(port.message, "PORT expected int, got 'eighty'")

    def test_type_checks_accept_valid_forms(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for n, b, u in (("-3", "YES", "http://h"), ("+7", "off", "redis://h:6379/0"), ("42", "0", "s3://bucket")):
            self.assertEqual(check_env_contract(specs, {"N": n, "B": b, "U": u}), [])

    def test_url_rejects_missing_host_and_bad_brackets(self) -> None:
        specs = parse_env_example("U= # type: url\n")
        for value in ("localhost", "http://", "http://[::1", ""):
            self.assertEqual([d.code for d in check_env_contract(specs, {"U": value})], ["type_mismatch"])

    def test_combined_diagnostics_are_sorted_and_deterministic(self) -> None:
        env = {"PORT": "x", "EXTRA": "1", "APP_NAME": "a", "GREETING": "g"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(list(reversed(self.specs)), dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(d.code, d.key) for d in first],
            [
                ("missing", "DATABASE_URL"),
                ("extra", "EXTRA"),
                ("type_mismatch", "PORT"),
                ("missing", "SIGNING_KEY"),
            ],
        )

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID_ENV, PORT=8080))

    def test_accepts_handwritten_specs(self) -> None:
        specs = [EnvSpec("LIMIT", type="int")]
        self.assertEqual(
            check_env_contract(specs, {"LIMIT": "ten"}),
            [Diagnostic("type_mismatch", "LIMIT", "LIMIT expected int, got 'ten'")],
        )


class MaskingTests(unittest.TestCase):
    def test_empty_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("SIGNING_SEED= # type: secret\n")
        self.assertFalse(is_sensitive_name("SIGNING_SEED"))
        result = check_env_contract(specs, {"SIGNING_SEED": ""})
        self.assertEqual(result[0].message, f"SIGNING_SEED expected secret, got {MASK}")

    def test_secret_value_reused_in_other_key_is_masked(self) -> None:
        specs = parse_env_example("SIGNING_SEED= # type: secret\nWORKERS=1 # type: int\n")
        result = check_env_contract(specs, {"SIGNING_SEED": "hunter2", "WORKERS": "x-hunter2"})
        self.assertEqual(result, [Diagnostic("type_mismatch", "WORKERS", f"WORKERS expected int, got {MASK}")])

    def test_sensitive_named_extra_value_is_masked_in_other_keys(self) -> None:
        specs = parse_env_example("WORKERS=1 # type: int\n")
        result = check_env_contract(specs, {"UNDOCUMENTED_TOKEN": "hunter2", "WORKERS": "hunter2"})
        self.assertNotIn("hunter2", format_diagnostics(result))

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        raw = "sk_" + "live_" + "abc123" * 3
        specs = parse_env_example("API_KEY_LIMIT=1 # type: int\nDB_PASSWORD=x # type: url\n")
        result = check_env_contract(specs, {"API_KEY_LIMIT": raw, "DB_PASSWORD": "hunter2"})
        output = format_diagnostics(result) + repr(result)
        self.assertNotIn(raw, output)
        self.assertNotIn("hunter2", output)
        self.assertEqual(output.count(MASK), 4)

    def test_non_sensitive_value_is_shown(self) -> None:
        specs = parse_env_example("WORKERS=1 # type: int\n")
        result = check_env_contract(specs, {"WORKERS": "many"})
        self.assertIn("'many'", format_diagnostics(result))

    def test_no_raw_values_in_full_report(self) -> None:
        specs = parse_env_example(EXAMPLE)
        secrets = {"SIGNING_KEY": "", "DB_PASSWORD": "hunter2", "GITHUB_TOKEN": "gh" + "p_" + "x" * 36}
        env = dict(VALID_ENV, PORT="x", **secrets)
        output = format_diagnostics(check_env_contract(specs, env))
        for value in secrets.values():
            if value:
                self.assertNotIn(value, output)

    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "OAUTH_CLIENT"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "DATABASE_URL", "APP_NAME"):
            self.assertFalse(is_sensitive_name(name), name)


if __name__ == "__main__":
    unittest.main()
