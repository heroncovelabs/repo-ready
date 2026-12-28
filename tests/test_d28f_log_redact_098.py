import dataclasses
import json
import unittest

from repo_ready.d28f_log_redact_098 import (
    REDACTED,
    LogRedactError,
    RedactionHit,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_json_lines,
    redact_record,
)

# Credential-shaped literals are assembled from parts so no full token sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xox" + "b-" + "1234-5678-" + "abcdEFGH" * 2
OPENAI_KEY = "sk" + "-" + "Ab3d" * 6
BEARER = "eyJ" + "hbGciOi" + ".payload.sig"
PASSWORD = "hunter2"
EMAIL = "alice" + "@" + "example.com"


class TestHappyPath(unittest.TestCase):
    def test_clean_record_is_unchanged(self) -> None:
        record = {"level": "info", "msg": "started", "count": 3, "ok": True, "ratio": 0.5, "extra": None}
        result = redact_record(record)
        self.assertEqual(result, RedactionResult(record, ()))
        self.assertFalse(result.redacted)

    def test_sensitive_keys_are_masked_wholesale(self) -> None:
        record = {"password": PASSWORD, "apiKey": {"nested": 1}, "X-Auth-Token": [1, 2], "user": "bob"}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"X-Auth-Token": REDACTED, "apiKey": REDACTED, "password": REDACTED, "user": "bob"},
        )
        self.assertEqual(
            result.hits,
            (
                RedactionHit("/X-Auth-Token", "sensitive-key"),
                RedactionHit("/apiKey", "sensitive-key"),
                RedactionHit("/password", "sensitive-key"),
            ),
        )
        self.assertTrue(result.redacted)

    def test_bearer_token_keeps_scheme(self) -> None:
        result = redact_record({"header": f"Bearer {BEARER}"})
        self.assertEqual(result.record, {"header": f"Bearer {REDACTED}"})
        self.assertEqual(result.hits, (RedactionHit("/header", "bearer-token"),))

    def test_api_key_shapes(self) -> None:
        msg = f"aws {AWS_KEY} gh {GITHUB_TOKEN} slack {SLACK_TOKEN} openai {OPENAI_KEY}"
        result = redact_record({"msg": msg})
        self.assertEqual(result.record["msg"], f"aws {REDACTED} gh {REDACTED} slack {REDACTED} openai {REDACTED}")
        self.assertEqual(result.hits, (RedactionHit("/msg", "api-key", 4),))

    def test_email_and_credential_pairs(self) -> None:
        result = redact_record({"msg": f"login {EMAIL} password={PASSWORD}; token: {PASSWORD}"})
        self.assertEqual(result.record["msg"], f"login {REDACTED} password={REDACTED}; token: {REDACTED}")
        self.assertEqual(
            result.hits,
            (RedactionHit("/msg", "credential-pair", 2), RedactionHit("/msg", "email")),
        )

    def test_url_credentials_keep_user_and_host(self) -> None:
        result = redact_record({"dsn": f"postgres://app:{PASSWORD}@db.internal:5432/app"})
        self.assertEqual(result.record["dsn"], f"postgres://app:{REDACTED}@db.internal:5432/app")
        self.assertEqual(result.hits, (RedactionHit("/dsn", "url-credential"),))

    def test_nested_paths_use_json_pointers(self) -> None:
        record = {"ctx": {"a/b": [{"m~": EMAIL}], "list": ("ok", EMAIL)}}
        result = redact_record(record)
        self.assertEqual(result.record, {"ctx": {"a/b": [{"m~": REDACTED}], "list": ["ok", REDACTED]}})
        self.assertEqual(
            [hit.path for hit in result.hits],
            ["/ctx/a~1b/0/m~0", "/ctx/list/1"],
        )

    def test_custom_policy(self) -> None:
        policy = RedactionPolicy(mask="***", sensitive_key_fragments=frozenset({"ssn"}))
        result = redact_record({"SSN": "123", "password": "kept", "msg": EMAIL}, policy)
        self.assertEqual(result.record, {"SSN": "***", "msg": "***", "password": "kept"})

    def test_input_is_not_mutated(self) -> None:
        record = {"msg": EMAIL, "inner": {"secret": PASSWORD}}
        redact_record(record)
        self.assertEqual(record, {"msg": EMAIL, "inner": {"secret": PASSWORD}})


class TestEdgeCases(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))

    def test_empty_strings_and_containers(self) -> None:
        record = {"msg": "", "items": [], "ctx": {}}
        self.assertEqual(redact_record(record).record, record)

    def test_already_redacted_text_is_idempotent(self) -> None:
        once = redact_record({"msg": f"Bearer {BEARER} token={PASSWORD} {EMAIL}"})
        twice = redact_record(once.record)
        self.assertEqual(twice.record, once.record)
        self.assertEqual(twice.hits, ())

    def test_custom_mask_matching_a_pattern_is_idempotent(self) -> None:
        policy = RedactionPolicy(mask="XXXX")
        once = redact_record({"msg": f"Bearer {BEARER}"}, policy)
        self.assertEqual(once.record["msg"], "Bearer XXXX")
        self.assertEqual(redact_record(once.record, policy).hits, ())

    def test_near_miss_shapes_are_kept(self) -> None:
        msg = "AKIA123 sk-short user@localhost tokens=  trailing bearer"
        self.assertEqual(redact_record({"msg": msg}).record["msg"], msg)

    def test_max_depth_boundary(self) -> None:
        policy = RedactionPolicy(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": [1]}}, policy).record, {"a": {"b": [1]}})
        with self.assertRaisesRegex(LogRedactError, r"max_depth 3 at /a/b/0"):
            redact_record({"a": {"b": [[1]]}}, policy)

    def test_depth_is_checked_under_sensitive_keys(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"secret": {"a": {}}}, RedactionPolicy(max_depth=2))

    def test_output_keys_and_hits_are_sorted(self) -> None:
        record = {"z": EMAIL, "a": EMAIL, "m": {"y": 1, "b": 2}}
        result = redact_record(record)
        self.assertEqual(list(result.record), ["a", "m", "z"])
        self.assertEqual(list(result.record["m"]), ["b", "y"])  # type: ignore[arg-type]
        self.assertEqual([hit.path for hit in result.hits], ["/a", "/z"])

    def test_deterministic_results(self) -> None:
        record = {"msg": f"{EMAIL} {AWS_KEY}", "token": PASSWORD, "list": [EMAIL, {"pwd": "x"}]}
        self.assertEqual(redact_record(record), redact_record(dict(reversed(list(record.items())))))

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            redact_record({}).hits = ()  # type: ignore[misc]


class TestJsonLines(unittest.TestCase):
    def test_single_line_is_canonical(self) -> None:
        line = json.dumps({"msg": f"hi {EMAIL}", "level": "warn", "café": "ü"})
        self.assertEqual(redact_json_line(line), '{"café":"ü","level":"warn","msg":"hi [REDACTED]"}')

    def test_multiple_lines_skip_blanks(self) -> None:
        text = '{"b": 1, "a": 2}\n\n   \n{"password": "x"}\n'
        self.assertEqual(redact_json_lines(text), ('{"a":2,"b":1}', '{"password":"[REDACTED]"}'))

    def test_empty_text(self) -> None:
        self.assertEqual(redact_json_lines(""), ())
        self.assertEqual(redact_json_lines("\n \n"), ())

    def test_malformed_line_reports_number_without_contents(self) -> None:
        text = '{"ok": 1}\n{"msg": "' + PASSWORD + '"\n'
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_lines(text)
        self.assertEqual(str(ctx.exception), "line 2: line is not valid JSON")
        self.assertNotIn(PASSWORD, str(ctx.exception))

    def test_line_errors(self) -> None:
        cases = {
            "": "line is empty",
            "  ": "line is empty",
            "[1, 2]": "line is not a JSON object",
            '"text"': "line is not a JSON object",
            '{"x": NaN}': "line is not valid JSON",
            '{"x": Infinity}': "line is not valid JSON",
            "{not json": "line is not valid JSON",
        }
        for line, message in cases.items():
            with self.subTest(line=line):
                with self.assertRaises(LogRedactError) as ctx:
                    redact_json_line(line)
                self.assertEqual(str(ctx.exception), message)

    def test_non_string_inputs(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "line must be a string"):
            redact_json_line(b"{}")  # type: ignore[arg-type]
        with self.assertRaisesRegex(LogRedactError, "text must be a string"):
            redact_json_lines(["{}"])  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_record_must_be_mapping(self) -> None:
        for bad in (None, [], "{}", 1):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(LogRedactError, "record must be a mapping"):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_keys(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "non-string key at /ctx"):
            redact_record({"ctx": {1: "x"}})  # type: ignore[dict-item]

    def test_unsupported_values(self) -> None:
        for bad in ({1, 2}, b"bytes", object()):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaisesRegex(LogRedactError, r"unsupported value type \w+ at /v"):
                    redact_record({"v": bad})

    def test_unsupported_value_under_sensitive_key(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "unsupported value type bytes at /secret"):
            redact_record({"secret": b"raw"})

    def test_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(LogRedactError, "non-finite number at /v/0"):
                    redact_record({"v": [bad]})

    def test_invalid_policy(self) -> None:
        cases = [
            ({"mask": ""}, "mask must be a non-empty string"),
            ({"mask": 1}, "mask must be a non-empty string"),
            ({"sensitive_key_fragments": {"token"}}, "must be a frozenset"),
            ({"sensitive_key_fragments": frozenset({""})}, "lower-case alphanumeric"),
            ({"sensitive_key_fragments": frozenset({"API_KEY"})}, "lower-case alphanumeric"),
            ({"max_depth": 0}, "max_depth must be a positive integer"),
            ({"max_depth": True}, "max_depth must be a positive integer"),
            ({"max_depth": 2.0}, "max_depth must be a positive integer"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(LogRedactError, message):
                    RedactionPolicy(**kwargs)  # type: ignore[arg-type]

    def test_policy_type_is_checked(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "policy must be a RedactionPolicy"):
            redact_record({}, {"mask": "x"})  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


if __name__ == "__main__":
    unittest.main()
