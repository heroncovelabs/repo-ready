import json
import unittest
from collections import OrderedDict

from repo_ready.d30b_log_redact_228 import (
    DEFAULT_MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionHit,
    RedactionResult,
    redact_json_line,
    redact_record,
)

# Credential-shaped values are assembled from parts so no full literal lives in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234567890" + "-abc"
OPENAI_KEY = "sk-" + "Zx9" * 8
BEARER = "Bearer " + "eyJ" + "hbGc" * 5 + ".payload.sig"


class TestRedactRecordHappyPath(unittest.TestCase):
    def test_secret_keys_are_replaced_wholesale(self) -> None:
        record = {
            "password": "hunter2",
            "api_key": 12345,
            "Authorization": BEARER,
            "sessionToken": {"nested": "value"},
            "client-secret": ["a", "b"],
            "user": "alice",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "Authorization": REDACTED,
                "api_key": REDACTED,
                "client-secret": REDACTED,
                "password": REDACTED,
                "sessionToken": REDACTED,
                "user": "alice",
            },
        )
        self.assertEqual(
            [hit.path for hit in result.hits],
            ["/Authorization", "/api_key", "/client-secret", "/password", "/sessionToken"],
        )
        self.assertTrue(all(hit.rule == "secret-key" and hit.count == 1 for hit in result.hits))

    def test_bearer_token_in_message(self) -> None:
        result = redact_record({"msg": f"sent header {BEARER} upstream"})
        self.assertEqual(result.record["msg"], f"sent header Bearer {REDACTED} upstream")
        self.assertEqual(result.hits, (RedactionHit("/msg", "bearer-token", 1),))

    def test_bearer_is_case_insensitive(self) -> None:
        result = redact_record({"msg": "auth=bearer hunter2"})
        self.assertEqual(result.record["msg"], f"auth=bearer {REDACTED}")

    def test_api_key_shapes(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, OPENAI_KEY):
            with self.subTest(key=key[:4]):
                result = redact_record({"msg": f"using {key} now"})
                self.assertEqual(result.record["msg"], f"using {REDACTED} now")
                self.assertEqual(result.hits, (RedactionHit("/msg", "api-key", 1),))

    def test_email_addresses(self) -> None:
        result = redact_record({"msg": "from alice.smith+logs@mail.example.org to bob@example.com"})
        self.assertEqual(result.record["msg"], f"from {REDACTED} to {REDACTED}")
        self.assertEqual(result.hits, (RedactionHit("/msg", "email", 2),))

    def test_url_credentials_keep_user_and_host(self) -> None:
        result = redact_record({"dsn": "postgres://app:hunter2@db.internal:5432/main"})
        self.assertEqual(result.record["dsn"], f"postgres://app:{REDACTED}@db.internal:5432/main")
        self.assertEqual(result.hits, (RedactionHit("/dsn", "url-credentials", 1),))

    def test_credential_pairs_in_text(self) -> None:
        result = redact_record({"msg": "login password=hunter2, token: abc123; pwd=x&next=1"})
        self.assertEqual(
            result.record["msg"],
            f"login password={REDACTED}, token: {REDACTED}; pwd={REDACTED}&next=1",
        )
        self.assertEqual(result.hits, (RedactionHit("/msg", "credential-pair", 3),))

    def test_credential_pair_takes_precedence_over_shapes(self) -> None:
        result = redact_record({"msg": f"api_key={GITHUB_TOKEN}"})
        self.assertEqual(result.record["msg"], f"api_key={REDACTED}")
        self.assertEqual(result.hits, (RedactionHit("/msg", "credential-pair", 1),))

    def test_nested_structures_and_pointer_paths(self) -> None:
        record = {
            "ctx": {"users": [{"email": "a@example.com"}, "plain"], "a/b~c": "c@example.com"},
            "level": "info",
        }
        result = redact_record(record)
        self.assertEqual(result.record["ctx"]["users"], [{"email": REDACTED}, "plain"])
        self.assertEqual(result.record["ctx"]["a/b~c"], REDACTED)
        self.assertEqual(
            result.hits,
            (
                RedactionHit("/ctx/a~1b~0c", "email", 1),
                RedactionHit("/ctx/users/0/email", "email", 1),
            ),
        )

    def test_multiple_rules_on_one_string_are_sorted_by_rule(self) -> None:
        result = redact_record({"msg": f"{BEARER} for ops@example.com key {AWS_KEY}"})
        self.assertEqual(result.record["msg"], f"Bearer {REDACTED} for {REDACTED} key {REDACTED}")
        self.assertEqual([hit.rule for hit in result.hits], ["api-key", "bearer-token", "email"])

    def test_extra_keys(self) -> None:
        result = redact_record({"ssn": "123-45-6789", "pin_code": 1234, "ok": 1}, extra_keys=["SSN", "pin"])
        self.assertEqual(result.record, {"ok": 1, "pin_code": REDACTED, "ssn": REDACTED})

    def test_clean_record_is_returned_unchanged(self) -> None:
        record = {"level": "info", "n": 3, "ratio": 0.5, "ok": True, "none": None, "tags": ["a", "b"]}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.hits, ())
        self.assertFalse(result.redacted)

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "hunter2", "ctx": {"msg": "bob@example.com"}}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_result_types(self) -> None:
        result = redact_record({"password": "hunter2"})
        self.assertIsInstance(result, RedactionResult)
        self.assertTrue(result.redacted)
        with self.assertRaises(AttributeError):
            result.hits = ()  # type: ignore[misc]


class TestEdgeCases(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}, hits=()))

    def test_empty_strings_and_containers(self) -> None:
        result = redact_record({"msg": "", "list": [], "obj": {}})
        self.assertEqual(result.record, {"list": [], "msg": "", "obj": {}})
        self.assertEqual(result.hits, ())

    def test_secret_key_with_empty_or_null_value_is_still_redacted(self) -> None:
        result = redact_record({"password": "", "token": None})
        self.assertEqual(result.record, {"password": REDACTED, "token": REDACTED})

    def test_near_miss_patterns_are_left_alone(self) -> None:
        record = {
            "msg": "AKIA" + "ABC" * 4 + " sk-short user@localhost Bearer",
            "url": "https://example.com/path",
        }
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.hits, ())

    def test_already_redacted_text_is_stable(self) -> None:
        once = redact_record({"msg": f"password=hunter2 {BEARER} bob@example.com"}).record
        twice = redact_record(once)
        self.assertEqual(twice.record, once)
        self.assertEqual(twice.hits, ())

    def test_deterministic_key_order(self) -> None:
        first = redact_record(OrderedDict([("b", 1), ("a", {"z": 1, "y": 2})]))
        second = redact_record({"a": {"y": 2, "z": 1}, "b": 1})
        self.assertEqual(list(first.record), ["a", "b"])
        self.assertEqual(list(first.record["a"]), ["y", "z"])
        self.assertEqual(json.dumps(first.record), json.dumps(second.record))

    def test_list_order_is_preserved(self) -> None:
        result = redact_record({"items": ["z", "a@example.com", "m"]})
        self.assertEqual(result.record["items"], ["z", REDACTED, "m"])

    def test_max_depth_boundaries(self) -> None:
        self.assertEqual(redact_record({"a": 1}, max_depth=1).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {}}, max_depth=1)
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, max_depth=1)
        self.assertEqual(redact_record({"a": [{}]}, max_depth=3).record, {"a": [{}]})
        with self.assertRaises(LogRedactError):
            redact_record({"a": [[{}]]}, max_depth=3)
        redact_record({"a": 1}, max_depth=256)

    def test_default_depth_limit(self) -> None:
        nested: dict = {}
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            nested = {"n": nested}
        redact_record(nested)
        with self.assertRaises(LogRedactError):
            redact_record({"n": nested})


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_mapping_record(self) -> None:
        for record in (None, [], "{}", 3, [("a", 1)]):
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)  # type: ignore[arg-type]

    def test_rejects_malformed_values(self) -> None:
        bad = [
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": -float("inf")},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"a": object()},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_malformed_values_under_secret_keys(self) -> None:
        for record in ({"password": float("nan")}, {"token": {1: "x"}}, {"secret": (1,)}):
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_bad_extra_keys(self) -> None:
        for extra_keys in ("ssn", b"ssn", [""], [" "], ["a b"], ["-x"], ["ssn\n"], [None], [3], 5):
            with self.subTest(extra_keys=extra_keys), self.assertRaises(LogRedactError):
                redact_record({}, extra_keys=extra_keys)  # type: ignore[arg-type]

    def test_rejects_bad_max_depth(self) -> None:
        for max_depth in (0, -1, 257, True, 1.0, "3", None):
            with self.subTest(max_depth=max_depth), self.assertRaises(LogRedactError):
                redact_record({}, max_depth=max_depth)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


class TestRedactJsonLine(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = json.dumps({"msg": "hi bob@example.com", "level": "info", "password": "hunter2", "n": 1})
        self.assertEqual(
            redact_json_line(line),
            '{"level":"info","msg":"hi [REDACTED]","n":1,"password":"[REDACTED]"}',
        )

    def test_unicode_is_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "caf\\u00e9"}'), '{"msg":"café"}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")
        self.assertEqual(redact_json_line("  {}  "), "{}")

    def test_options_are_forwarded(self) -> None:
        self.assertEqual(redact_json_line('{"ssn": "1"}', extra_keys=["ssn"]), '{"ssn":"[REDACTED]"}')
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": {}}', max_depth=1)

    def test_is_deterministic(self) -> None:
        a = redact_json_line('{"b": 1, "a": "x@example.com"}')
        b = redact_json_line('{"a": "y@example.com", "b": 1}')
        self.assertEqual(a, b)

    def test_rejects_malformed_lines(self) -> None:
        bad = [
            "",
            "   ",
            "{not json",
            '{"a": 1}\n',
            '{"a": 1}\r\n',
            '{"a":\n1}',
            '{"a": 1} {"b": 2}',
            "[]",
            '"text"',
            "null",
            "42",
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
            '{"a": 1, "a": 2}',
            '{"o": {"k": 1, "k": 2}}',
            "[" * 100000 + "]" * 100000,
        ]
        for line in bad:
            with self.subTest(line=line[:30]), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_rejects_non_string_line(self) -> None:
        for line in (None, b"{}", {}, 1):
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
