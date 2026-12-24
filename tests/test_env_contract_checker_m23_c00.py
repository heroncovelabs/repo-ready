import unittest

from repo_ready.env_contract_checker_m23_c00 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo app" # the display name
PORT=8080 # type: int
DEBUG=false  # type: bool
API_URL='https://api.example.test' # type: url
SIGNING_MATERIAL=changeme # type: secret
DB_PASSWORD=
LOG_LEVEL=info # optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "API_URL": "https://api.example.test/v1",
    "SIGNING_MATERIAL": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_entries_in_file_order(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            [entry.name for entry in entries],
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SIGNING_MATERIAL", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(entries[1], EnvEntry("PORT", "int", True, 3, "8080"))

    def test_type_annotations_and_default_type(self) -> None:
        types = {entry.name: entry.type for entry in parse_env_example(EXAMPLE)}
        self.assertEqual(types["APP_NAME"], "str")
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["API_URL"], "url")
        self.assertEqual(types["SIGNING_MATERIAL"], "secret")

    def test_quoted_values(self) -> None:
        text = 'A="hello # world" # type: str\nB=\'it is # literal\'\nC="line\\nbreak \\"q\\""\nD=""\n'
        values = {entry.name: entry.default for entry in parse_env_example(text)}
        self.assertEqual(values, {"A": "hello # world", "B": "it is # literal", "C": 'line\nbreak "q"', "D": ""})

    def test_unquoted_inline_comment_and_hash_inside_value(self) -> None:
        (entry,) = parse_env_example("URL=http://x/#frag # type: url\n")
        self.assertEqual((entry.default, entry.type), ("http://x/#frag", "url"))

    def test_optional_marker(self) -> None:
        entries = {entry.name: entry for entry in parse_env_example("A=1 # type: int, optional\nB=2 # type: int\n")}
        self.assertFalse(entries["A"].required)
        self.assertTrue(entries["B"].required)

    def test_comments_and_blank_lines_ignored(self) -> None:
        self.assertEqual(parse_env_example("\n# only a comment\n   # indented\n\n"), ())

    def test_errors_do_not_echo_line_content(self) -> None:
        for text in ("not an assignment hunter2", 'A="hunter2', "A='hunter2", 'A="hunter2" trailing'):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn("line 1", str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_duplicate_key_and_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")
        with self.assertRaisesRegex(ValueError, "unknown type 'float'"):
            parse_env_example("A=1 # type: float\n")

    def test_default_hidden_from_repr(self) -> None:
        (entry,) = parse_env_example("TOKEN=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(entry))


class TestCheckEnvContract(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "ok")

    def test_accepts_parsed_entries(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "DB_PASSWORD")}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [(MISSING, "DB_PASSWORD"), (MISSING, "PORT")])
        self.assertEqual(report.diagnostics[1].message, "required key 'PORT' is missing")

    def test_optional_key_may_be_absent(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID)
        self.assertTrue(check_env_contract(EXAMPLE, VALID).ok)

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])
        self.assertTrue(check_env_contract(EXAMPLE, candidate, allow_extra=True).ok)

    def test_extra_sensitive_key_value_not_reported(self) -> None:
        report = check_env_contract(EXAMPLE, dict(VALID, OTHER_TOKEN="hunter2-extra"))
        self.assertEqual([(d.kind, d.key, d.value) for d in report.diagnostics], [(EXTRA, "OTHER_TOKEN", "")])
        self.assertNotIn("hunter2-extra", report.format())

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", API_URL="not a url")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key, d.expected_type, d.value) for d in report.diagnostics],
            [
                (TYPE_MISMATCH, "API_URL", "url", "not a url"),
                (TYPE_MISMATCH, "DEBUG", "bool", "maybe"),
                (TYPE_MISMATCH, "PORT", "int", "eighty"),
            ],
        )
        self.assertEqual(report.diagnostics[2].message, "key 'PORT' expects int, got 'eighty'")

    def test_accepted_type_spellings(self) -> None:
        text = "N=1 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for n, b, u in (("-3", "TRUE", "http://h"), ("+0", "off", "postgres://db:5432/x"), ("42", "1", "https://h/p?q")):
            with self.subTest(n=n, b=b, u=u):
                self.assertTrue(check_env_contract(text, {"N": n, "B": b, "U": u}).ok)

    def test_diagnostics_sorted_by_kind_then_key(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA_KEY="1")
        del candidate["APP_NAME"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [(MISSING, "APP_NAME"), (EXTRA, "EXTRA_KEY"), (TYPE_MISMATCH, "PORT")],
        )
        self.assertEqual(report, check_env_contract(EXAMPLE, dict(reversed(list(candidate.items())))))
        self.assertEqual(len(report.format().splitlines()), 3)

    def test_non_string_candidate_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(VALID, PORT=8080))  # type: ignore[dict-item]


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "DB_PASSWORD", "GITHUB_TOKEN", "client_secret", "AUTH_HEADER", "SENTRY_DSN"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "APP_NAME", "LOG_LEVEL"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_sensitive_named_value_masked_but_plain_value_shown(self) -> None:
        raw = "hunter2-" + "x" * 8
        text = "SESSION_ID=1 # type: int\nWORKERS=1 # type: int\n"
        report = check_env_contract(text, {"SESSION_ID": raw, "WORKERS": raw})
        values = {d.key: d.value for d in report.diagnostics}
        self.assertEqual(values, {"SESSION_ID": MASK, "WORKERS": raw})

    def test_secret_annotated_empty_value_is_mismatch_and_masked(self) -> None:
        report = check_env_contract("OPAQUE=x # type: secret\n", {"OPAQUE": ""})
        self.assertEqual([(d.kind, d.key, d.value) for d in report.diagnostics], [(TYPE_MISMATCH, "OPAQUE", MASK)])
        self.assertTrue(check_env_contract("OPAQUE=x # type: secret\n", {"OPAQUE": "hunter2"}).ok)

    def test_raw_secret_never_in_any_output(self) -> None:
        raw = "hunter2-" + "s3cr3t"
        text = "API_KEY=x # type: int\nDB_PASSWORD=x # type: url\nPORT=1 # type: int\n"
        report = check_env_contract(text, {"API_KEY": raw, "DB_PASSWORD": raw, "PORT": "1", "AUTH_TOKEN": raw})
        self.assertEqual([d.kind for d in report.diagnostics], [EXTRA, TYPE_MISMATCH, TYPE_MISMATCH])
        rendered = report.format() + repr(report) + "".join(str(d) for d in report.diagnostics)
        self.assertNotIn(raw, rendered)
        self.assertIn(MASK, rendered)

    def test_secret_type_entry_is_sensitive(self) -> None:
        (entry,) = parse_env_example("OPAQUE=x # type: secret\n")
        self.assertTrue(entry.sensitive)
        self.assertEqual(mask_value("hunter2", entry.sensitive), MASK)

    def test_url_credentials_masked(self) -> None:
        self.assertEqual(mask_value("postgres://admin:hunter2@db:5432/app", False), f"postgres://{MASK}@db:5432/app")
        self.assertEqual(mask_value("https://example.test/x", False), "https://example.test/x")
        report = check_env_contract("DATABASE_URL=x # type: int\n", {"DATABASE_URL": "postgres://u:hunter2@db/app"})
        self.assertNotIn("hunter2", report.format())


if __name__ == "__main__":
    unittest.main()
