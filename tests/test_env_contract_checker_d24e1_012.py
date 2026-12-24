import tempfile
import textwrap
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.env_contract_checker_d24e1_012 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvDiagnostic,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME="repo ready"
    PORT=8080  # type: int
    DEBUG=false # type: bool, optional
    BASE_URL='https://example.com/app'  # type: url
    SIGNING_MATERIAL=  # type: secret

    export DB_PASSWORD=changeme
    """
)

# Plain stand-ins; never realistic credentials.
SECRET_VALUE = "hunter2-" + "xyz" * 3
PASSWORD_VALUE = "correct-" + "horse"


def valid_candidate() -> dict[str, str]:
    return {
        "APP_NAME": "repo ready",
        "PORT": "8080",
        "DEBUG": "true",
        "BASE_URL": "https://example.com/app",
        "SIGNING_MATERIAL": SECRET_VALUE,
        "DB_PASSWORD": PASSWORD_VALUE,
    }


def kinds_and_keys(diagnostics: list[EnvDiagnostic]) -> list[tuple[str, str]]:
    return [(item.kind, item.key) for item in diagnostics]


class ParseTests(unittest.TestCase):
    def test_parses_entries_in_file_order(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            entries,
            (
                EnvEntry("APP_NAME", "repo ready", "str", True, 2),
                EnvEntry("PORT", "8080", "int", True, 3),
                EnvEntry("DEBUG", "false", "bool", False, 4),
                EnvEntry("BASE_URL", "https://example.com/app", "url", True, 5),
                EnvEntry("SIGNING_MATERIAL", "", "secret", True, 6),
                EnvEntry("DB_PASSWORD", "changeme", "str", True, 8),
            ),
        )

    def test_quoted_values_keep_hash_and_unescape(self) -> None:
        entries = parse_env_example('A="x # y"  # type: str\nB="say \\"hi\\""\nC=\'a#b\'\n')
        self.assertEqual([entry.example for entry in entries], ["x # y", 'say "hi"', "a#b"])

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        (entry,) = parse_env_example("COLOR=#fff#000 # a colour\n")
        self.assertEqual(entry.example, "#fff#000")

    def test_comment_only_value_is_empty(self) -> None:
        (entry,) = parse_env_example("TOKEN= # type: secret\n")
        self.assertEqual((entry.example, entry.type), ("", "secret"))

    def test_type_annotation_is_case_insensitive(self) -> None:
        (entry,) = parse_env_example("PORT=1 # type: INT\n")
        self.assertEqual(entry.type, "int")

    def test_rejects_malformed_input(self) -> None:
        for text in ("NOVALUE\n", "1BAD=x\n", "A=1\nA=2\n", 'A="open\n', "A=1 # type: float\n", 'A="x" y\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, ".env.example")
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))

    def test_entries_are_frozen(self) -> None:
        (entry,) = parse_env_example("A=1\n")
        with self.assertRaises(FrozenInstanceError):
            entry.key = "B"  # type: ignore[misc]


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.entries, valid_candidate()), [])

    def test_optional_key_may_be_absent(self) -> None:
        candidate = valid_candidate()
        del candidate["DEBUG"]
        self.assertEqual(check_env_contract(self.entries, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = valid_candidate()
        del candidate["PORT"]
        del candidate["APP_NAME"]
        diagnostics = check_env_contract(self.entries, candidate)
        self.assertEqual(kinds_and_keys(diagnostics), [(MISSING, "APP_NAME"), (MISSING, "PORT")])
        self.assertIsNone(diagnostics[1].value)
        self.assertEqual(diagnostics[1].message, "PORT is required by .env.example line 3")

    def test_extra_undocumented_keys(self) -> None:
        candidate = valid_candidate()
        candidate["UNUSED"] = "1"
        diagnostics = check_env_contract(self.entries, candidate)
        self.assertEqual(kinds_and_keys(diagnostics), [(EXTRA, "UNUSED")])
        self.assertEqual(diagnostics[0].message, "UNUSED='1' is not documented in .env.example")

    def test_type_mismatches(self) -> None:
        candidate = valid_candidate()
        candidate.update(PORT="eighty", DEBUG="maybe", BASE_URL="example.com")
        diagnostics = check_env_contract(self.entries, candidate)
        self.assertEqual(
            kinds_and_keys(diagnostics),
            [(TYPE_MISMATCH, "BASE_URL"), (TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "PORT")],
        )
        self.assertEqual(diagnostics[2].message, "PORT='eighty': expected an integer (int)")
        self.assertEqual(diagnostics[2].value, "'eighty'")

    def test_accepted_type_spellings(self) -> None:
        entries = parse_env_example("N=0 # type: int\nB=1 # type: bool\nU= # type: url\n")
        for candidate in (
            {"N": "-42", "B": "YES", "U": "postgres://db.local:5432/app"},
            {"N": "+7", "B": "off", "U": "http://localhost"},
        ):
            with self.subTest(candidate=candidate):
                self.assertEqual(check_env_contract(entries, candidate), [])

    def test_diagnostics_are_sorted_and_deterministic(self) -> None:
        candidate = {"ZED": "1", "PORT": "x", "AAA": "2", "BASE_URL": "https://h"}
        first = check_env_contract(self.entries, candidate)
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(first, check_env_contract(self.entries, reordered))
        self.assertEqual(
            kinds_and_keys(first),
            [
                (MISSING, "APP_NAME"),
                (MISSING, "DB_PASSWORD"),
                (MISSING, "SIGNING_MATERIAL"),
                (EXTRA, "AAA"),
                (EXTRA, "ZED"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )

    def test_non_string_candidate_value_raises_without_value(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_env_contract(self.entries, {"PORT": 8080})  # type: ignore[dict-item]
        self.assertNotIn("8080", str(ctx.exception))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY", "BASE_URL", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_type_mismatch_is_masked(self) -> None:
        entries = parse_env_example("HIDDEN_PORT= # type: secret\n")
        self.assertEqual(check_env_contract(entries, {"HIDDEN_PORT": SECRET_VALUE}), [])
        diagnostics = check_env_contract(entries, {"HIDDEN_PORT": "  "})
        self.assertEqual(kinds_and_keys(diagnostics), [(TYPE_MISMATCH, "HIDDEN_PORT")])
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertEqual(diagnostics[0].message, f"HIDDEN_PORT={MASK}: expected a non-empty secret (secret)")

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        entries = parse_env_example("SESSION_TTL=60 # type: int\n")
        diagnostics = check_env_contract(entries, {"SESSION_TTL": SECRET_VALUE})
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertEqual(diagnostics[0].message, f"SESSION_TTL={MASK}: expected an integer (int)")

    def test_secret_url_type_mismatch_is_masked(self) -> None:
        entries = (EnvEntry("UPSTREAM", "", "url"),)
        self.assertEqual(check_env_contract(entries, {"UPSTREAM": "not a url"})[0].value, "'not a url'")
        entries = (EnvEntry("UPSTREAM_DSN", "", "url"),)
        diagnostics = check_env_contract(entries, {"UPSTREAM_DSN": SECRET_VALUE})
        self.assertEqual(diagnostics[0].value, MASK)

    def test_extra_sensitive_key_is_masked(self) -> None:
        diagnostics = check_env_contract((), {"STRIPE_API_KEY": SECRET_VALUE})
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertEqual(diagnostics[0].message, f"STRIPE_API_KEY={MASK} is not documented in .env.example")

    def test_raw_secrets_never_appear_in_any_output(self) -> None:
        entries = parse_env_example(EXAMPLE + "LOGIN_TOKEN_TTL=5 # type: int\nVAULT=1 # type: secret\n")
        candidate = {
            "PORT": "not-a-port",
            "DB_PASSWORD": PASSWORD_VALUE,
            "SIGNING_MATERIAL": SECRET_VALUE,
            "LOGIN_TOKEN_TTL": SECRET_VALUE,
            "VAULT": SECRET_VALUE,
            "EXTRA_SECRET": PASSWORD_VALUE,
        }
        diagnostics = check_env_contract(entries, candidate)
        rendered = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertIn(f"type_mismatch: LOGIN_TOKEN_TTL={MASK}", rendered)
        self.assertIn(f"extra: EXTRA_SECRET={MASK}", rendered)
        self.assertNotIn(PASSWORD_VALUE, rendered)
        self.assertNotIn(SECRET_VALUE, rendered)
        # PORT is neither secret-annotated nor sensitive-named, so it is shown.
        self.assertIn("type_mismatch: PORT='not-a-port'", rendered)

    def test_mask_does_not_reveal_length(self) -> None:
        entries = (EnvEntry("API_TOKEN", "", "int"),)
        short = check_env_contract(entries, {"API_TOKEN": "a"})[0].value
        long = check_env_contract(entries, {"API_TOKEN": "a" * 40})[0].value
        self.assertEqual(short, long)
        self.assertEqual(short, MASK)


if __name__ == "__main__":
    unittest.main()
