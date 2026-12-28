import copy
import dataclasses
import json
import unittest

from repo_ready.d28f_log_redact_178 import (
    DEFAULT_MAX_DEPTH,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionResult,
    redact_json_line,
    redact_record,
)

# Credential-shaped values are assembled from parts so no full literal appears in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234-abcd" * 2
OPENAI_STYLE_KEY = "sk-" + "Zy9" * 8
BEARER_VALUE = "eyJhbGci" + "OiJIUzI1" + ".payload.sig"


class TestHappyPaths(unittest.TestCase):
    def test_secret_named_keys_are_replaced_whole(self) -> None:
        record = {"password": "hunter2", "api_key": 12345, "Authorization": "Basic abc", "user": "bob"}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"Authorization": REDACTED, "api_key": REDACTED, "password": REDACTED, "user": "bob"},
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("/Authorization", "secret-key"),
                Redaction("/api_key", "secret-key"),
                Redaction("/password", "secret-key"),
            ),
        )
        self.assertTrue(result.changed)

    def test_secret_key_matching_ignores_case_and_separators(self) -> None:
        record = {"X-Session-Token": "t", "clientSecret": "s", "DB_PASSWD": "p", "set-cookie": "c"}
        result = redact_record(record)
        self.assertEqual(set(result.record.values()), {REDACTED})

    def test_secret_key_with_container_value(self) -> None:
        result = redact_record({"credentials": {"user": "u", "pass": "p"}, "tokens": ["a", "b"]})
        self.assertEqual(result.record, {"credentials": REDACTED, "tokens": REDACTED})

    def test_secret_key_with_null_is_kept(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertFalse(result.changed)

    def test_bearer_token_in_message(self) -> None:
        result = redact_record({"msg": f"header Bearer {BEARER_VALUE} sent"})
        self.assertEqual(result.record["msg"], f"header Bearer {REDACTED} sent")
        self.assertEqual(result.redactions, (Redaction("/msg", "bearer-token"),))

    def test_bearer_keeps_original_case(self) -> None:
        result = redact_record({"msg": f"bearer {BEARER_VALUE}"})
        self.assertEqual(result.record["msg"], f"bearer {REDACTED}")

    def test_api_key_shapes(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, OPENAI_STYLE_KEY):
            with self.subTest(key=key[:4]):
                result = redact_record({"msg": f"using {key} now"})
                self.assertEqual(result.record["msg"], f"using {REDACTED} now")
                self.assertEqual(result.redactions, (Redaction("/msg", "api-key"),))

    def test_email_addresses(self) -> None:
        result = redact_record({"msg": "from alice.smith+x@mail.example.co.uk to bob@example.org"})
        self.assertEqual(result.record["msg"], f"from {REDACTED} to {REDACTED}")
        self.assertEqual(result.redactions, (Redaction("/msg", "email"),))

    def test_url_credentials(self) -> None:
        result = redact_record({"dsn": "postgres://admin:hunter2@db.internal:5432/app"})
        self.assertEqual(result.record["dsn"], f"postgres://admin:{REDACTED}@db.internal:5432/app")
        self.assertEqual(result.redactions, (Redaction("/dsn", "url-credentials"),))

    def test_credential_assignments(self) -> None:
        result = redact_record({"msg": "login db_password=hunter2, apiKey: abc123&next=1"})
        self.assertEqual(result.record["msg"], f"login db_password={REDACTED}, apiKey: {REDACTED}&next=1")
        self.assertEqual(result.redactions, (Redaction("/msg", "credential-assignment"),))

    def test_multiple_rules_in_one_string_are_sorted(self) -> None:
        result = redact_record({"msg": f"user bob@example.org Bearer {BEARER_VALUE} key {AWS_KEY}"})
        self.assertEqual(
            [r.rule for r in result.redactions],
            ["api-key", "bearer-token", "email"],
        )
        self.assertNotIn("bob@example.org", result.record["msg"])

    def test_nested_paths_use_json_pointers(self) -> None:
        record = {"ctx": {"a/b": {"c~d": "bob@example.org"}}, "items": [{"x": 1}, "eve@example.org"]}
        result = redact_record(record)
        self.assertEqual(
            result.redactions,
            (Redaction("/ctx/a~1b/c~0d", "email"), Redaction("/items/1", "email")),
        )
        self.assertEqual(result.record["items"], [{"x": 1}, REDACTED])

    def test_non_string_scalars_pass_through(self) -> None:
        record = {"n": 3, "f": 1.5, "b": True, "z": None, "s": "plain text"}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.redactions, ())
        self.assertFalse(result.changed)

    def test_tuples_are_accepted_as_arrays(self) -> None:
        self.assertEqual(redact_record({"xs": ("a@example.org",)}).record, {"xs": [REDACTED]})

    def test_json_line(self) -> None:
        line = json.dumps({"level": "info", "password": "hunter2", "msg": "hi bob@example.org"})
        self.assertEqual(
            redact_json_line(line),
            '{"level":"info","msg":"hi [REDACTED]","password":"[REDACTED]"}',
        )

    def test_json_line_keeps_unicode(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "caf\\u00e9"}'), '{"msg":"café"}')


class TestEdgeCases(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_empty_strings_and_containers(self) -> None:
        record = {"s": "", "l": [], "d": {}}
        self.assertEqual(redact_record(record).record, {"d": {}, "l": [], "s": ""})

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "hunter2", "nested": {"msg": "bob@example.org"}}
        original = copy.deepcopy(record)
        redact_record(record)
        self.assertEqual(record, original)

    def test_output_keys_are_sorted(self) -> None:
        result = redact_record({"b": 1, "a": {"z": 1, "y": 2}})
        self.assertEqual(list(result.record), ["a", "b"])
        self.assertEqual(list(result.record["a"]), ["y", "z"])

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        first = {"msg": "bob@example.org", "token": "x", "dsn": "s3://k:v@host"}
        second = dict(reversed(list(first.items())))
        self.assertEqual(redact_record(first), redact_record(second))
        self.assertEqual(redact_json_line(json.dumps(first)), redact_json_line(json.dumps(second)))

    def test_redaction_is_idempotent(self) -> None:
        record = {
            "password": "hunter2",
            "msg": f"Bearer {BEARER_VALUE} token={AWS_KEY} https://u:p@h bob@example.org",
        }
        once = redact_record(record)
        twice = redact_record(once.record)
        self.assertEqual(twice.record, once.record)
        self.assertEqual(twice.redactions, ())

    def test_short_bearer_words_are_not_tokens(self) -> None:
        msg = "the bearer of news"
        self.assertEqual(redact_record({"msg": msg}).record["msg"], msg)

    def test_near_miss_api_key_is_kept(self) -> None:
        msg = "AKIA" + "ABCD" * 3
        self.assertEqual(redact_record({"msg": msg}).record["msg"], msg)

    def test_max_depth_boundary(self) -> None:
        record = {"a": {"b": {"c": 1}}}
        self.assertEqual(redact_record(record, max_depth=3).record, record)
        with self.assertRaises(LogRedactError) as ctx:
            redact_record(record, max_depth=2)
        self.assertEqual(str(ctx.exception), "/a/b: nesting exceeds max_depth 2")

    def test_max_depth_one_allows_flat_record(self) -> None:
        self.assertEqual(redact_record({"a": 1}, max_depth=1).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, max_depth=1)

    def test_default_max_depth(self) -> None:
        record: dict = {}
        node = record
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        redact_record(record)
        node["n"] = {}
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redactions = ()  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def assert_error(self, message: str, func, *args, **kwargs) -> LogRedactError:  # type: ignore[no-untyped-def]
        with self.assertRaises(LogRedactError) as ctx:
            func(*args, **kwargs)
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)
        return ctx.exception

    def test_record_must_be_mapping(self) -> None:
        for bad in (None, [], "{}", 1):
            with self.subTest(bad=bad):
                self.assert_error("record must be a JSON object", redact_record, bad)

    def test_non_string_keys(self) -> None:
        self.assert_error("record: keys must be strings", redact_record, {1: "x"})
        self.assert_error("/a: keys must be strings", redact_record, {"a": {None: "x"}})

    def test_unsupported_value_types(self) -> None:
        self.assert_error("/a/0: unsupported value type set", redact_record, {"a": [{"x"}]})
        self.assert_error("/b: unsupported value type bytes", redact_record, {"b": b"hunter2"})

    def test_non_finite_numbers(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                self.assert_error("/x: numbers must be finite", redact_record, {"x": bad})

    def test_invalid_value_under_secret_key_is_still_rejected(self) -> None:
        self.assert_error("/password: unsupported value type bytes", redact_record, {"password": b"x"})

    def test_invalid_max_depth(self) -> None:
        self.assert_error("max_depth must be at least 1", redact_record, {}, max_depth=0)
        self.assert_error("max_depth must be an integer", redact_record, {}, max_depth=True)
        self.assert_error("max_depth must be an integer", redact_json_line, "{}", max_depth=2.0)

    def test_line_must_be_string(self) -> None:
        self.assert_error("line must be a string", redact_json_line, b"{}")

    def test_empty_line(self) -> None:
        for line in ("", "   \n"):
            with self.subTest(line=line):
                self.assert_error("line is empty", redact_json_line, line)

    def test_malformed_json_does_not_leak_contents(self) -> None:
        error = self.assert_error("line is not valid JSON", redact_json_line, '{"password": "hunter2"')
        self.assertNotIn("hunter2", str(error))
        self.assertIsNone(error.__cause__)

    def test_json_non_finite_constants_rejected(self) -> None:
        self.assert_error("line is not valid JSON", redact_json_line, '{"x": NaN}')

    def test_json_line_must_hold_object(self) -> None:
        for line in ("[]", '"text"', "1", "null"):
            with self.subTest(line=line):
                self.assert_error("record must be a JSON object", redact_json_line, line)

    def test_json_line_depth_limit(self) -> None:
        self.assert_error("/a: nesting exceeds max_depth 1", redact_json_line, '{"a": {}}', max_depth=1)


if __name__ == "__main__":
    unittest.main()
