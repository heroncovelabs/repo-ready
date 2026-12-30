import copy
import json
import unittest

from repo_ready.d30b_log_redact_088 import (
    DEFAULT_MASK,
    MAX_DEPTH_LIMIT,
    RULE_NAMES,
    LogRedactError,
    Redaction,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
)

# Credential-shaped values are assembled from parts so no literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xoxb" + "-" + "1234567890-abcdef"
SK_KEY = "sk" + "-" + "Zy9" * 8
JWT = "eyJ" + "hbGciOi" + "." + "eyJ" + "zdWIiOi" + "." + "c2lnbmF0dXJl"
BEARER = "abc" + "DEF123" + "._-~+/="
M = DEFAULT_MASK


def redact_text(text: str) -> tuple[str, tuple[Redaction, ...]]:
    result = redact_record({"msg": text})
    return result.record["msg"], result.redactions


def rules(redactions: tuple[Redaction, ...]) -> list[str]:
    return [r.rule for r in redactions]


class TestTextRules(unittest.TestCase):
    def test_bearer_token_keeps_scheme(self) -> None:
        self.assertEqual(
            redact_text("Authorization: Bearer " + BEARER),
            ("Authorization: Bearer " + M, (Redaction("/msg", "bearer_token"),)),
        )
        self.assertEqual(redact_text("bearer\t" + BEARER)[0], "bearer\t" + M)

    def test_url_credentials(self) -> None:
        text, found = redact_text("connect postgres://admin:hunter2@db.internal:5432/app")
        self.assertEqual(text, "connect postgres://" + M + "@db.internal:5432/app")
        self.assertEqual(rules(found), ["url_credentials"])

    def test_key_value_credentials(self) -> None:
        cases = {
            "password=hunter2 user=bob": "password=" + M + " user=bob",
            'api_key: "hunter2"': 'api_key: "' + M + '"',
            "Token = hunter2, next": "Token = " + M + ", next",
            "a=1&client-secret=hunter2&b=2": "a=1&client-secret=" + M + "&b=2",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (expected, (Redaction("/msg", "key_value"),)))

    def test_api_key_patterns(self) -> None:
        cases = [
            (AWS_KEY, "aws_access_key"),
            (GITHUB_TOKEN, "github_token"),
            (SLACK_TOKEN, "slack_token"),
            (SK_KEY, "secret_key"),
            (JWT, "jwt"),
            ("alice.smith+logs@example.co.uk", "email"),
        ]
        for secret, rule in cases:
            with self.subTest(rule=rule):
                self.assertEqual(redact_text(f"saw {secret} here"), (f"saw {M} here", (Redaction("/msg", rule),)))

    def test_multiple_rules_in_one_string_sorted(self) -> None:
        text, found = redact_text(f"user bob@example.com key {AWS_KEY} and bob@example.com")
        self.assertEqual(text, f"user {M} key {M} and {M}")
        self.assertEqual(rules(found), ["aws_access_key", "email"])

    def test_near_misses_are_untouched(self) -> None:
        for text in (
            "",
            "plain message",
            "AKIA" + "ABCD" * 3,
            "AKIA" + "abcd" * 4,
            "sk-short",
            "user@localhost",
            "@example.com",
            "https://example.com/path",
            "bearer",
            "tokenize the input",
        ):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (text, ()))

    def test_already_redacted_is_stable(self) -> None:
        once = redact_record({"msg": "password=hunter2 Bearer " + BEARER}).record
        self.assertEqual(redact_record(once), RedactionResult(once, ()))


class TestRedactRecord(unittest.TestCase):
    def test_sensitive_keys_replace_any_value(self) -> None:
        record = {
            "Password": "hunter2",
            "X-API-Key": 12345,
            "auth": {"refresh_token": ["a", "b"], "kind": "oauth"},
            "cookie": None,
            "level": "info",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"Password": M, "X-API-Key": M, "auth": {"refresh_token": M, "kind": "oauth"}, "cookie": M, "level": "info"},
        )
        self.assertEqual(
            [r.to_dict() for r in result.redactions],
            [
                {"path": "/Password", "rule": "sensitive_key"},
                {"path": "/X-API-Key", "rule": "sensitive_key"},
                {"path": "/auth/refresh_token", "rule": "sensitive_key"},
                {"path": "/cookie", "rule": "sensitive_key"},
            ],
        )
        self.assertTrue(result.changed)

    def test_nested_lists_and_pointer_escaping(self) -> None:
        record = {"events": [{"note": "mail bob@example.com"}, "ok"], "a/b~c": "pwd=hunter2"}
        result = redact_record(record)
        self.assertEqual(result.record, {"events": [{"note": "mail " + M}, "ok"], "a/b~c": "pwd=" + M})
        self.assertEqual(
            result.redactions,
            (Redaction("/a~1b~0c", "key_value"), Redaction("/events/0/note", "email")),
        )

    def test_keys_are_not_rewritten_and_scalars_pass_through(self) -> None:
        record = {"bob@example.com": 1, "n": 1.5, "flag": False, "none": None, "big": 10**30}
        self.assertEqual(redact_record(record), RedactionResult(record, ()))

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual((result.record, result.redactions, result.changed), ({}, (), False))

    def test_input_not_mutated_and_deterministic(self) -> None:
        record = {"b": {"token": "x"}, "a": ["Bearer " + BEARER]}
        snapshot = copy.deepcopy(record)
        first = redact_record(record)
        self.assertEqual(record, snapshot)
        self.assertEqual(first, redact_record(record))
        self.assertEqual(list(first.record), ["b", "a"])
        self.assertEqual([r.path for r in first.redactions], ["/a/0", "/b/token"])

    def test_custom_config(self) -> None:
        config = RedactionConfig(mask="***", sensitive_keys=["Session-ID", "session_id"])
        self.assertEqual(config.sensitive_keys, ("session_id",))
        result = redact_record({"session-id": "s", "password": "p", "m": AWS_KEY}, config)
        self.assertEqual(result.record, {"session-id": "***", "password": "p", "m": "***"})

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        ok = {"a": {"b": ["deep"]}}
        self.assertEqual(redact_record(ok, config).record, ok)
        self.assertEqual(redact_record({"a": {"b": {"c": 1}}}, config).record, {"a": {"b": {"c": 1}}})
        for too_deep in ({"a": {"b": [["x"]]}}, {"a": {"b": {"c": {}}}}):
            with self.subTest(record=too_deep), self.assertRaises(LogRedactError):
                redact_record(too_deep, config)
        self.assertEqual(redact_record({"a": 1}, RedactionConfig(max_depth=1)).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, RedactionConfig(max_depth=1))

    def test_sensitive_subtree_is_still_validated(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"password": {"x": float("nan")}})

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "{}",
            {1: "x"},
            {"a": {None: 1}},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": -float("inf")},
            {"a": object()},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_bad_config_argument(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"mask": "x"})

    def test_rule_names(self) -> None:
        self.assertEqual(RULE_NAMES[0], "sensitive_key")
        self.assertEqual(len(set(RULE_NAMES)), len(RULE_NAMES))


class TestRedactionConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = RedactionConfig()
        self.assertEqual(config.mask, M)
        self.assertEqual(list(config.sensitive_keys), sorted(config.sensitive_keys))
        self.assertEqual(config.max_depth, 32)
        self.assertEqual(config, RedactionConfig(sensitive_keys=reversed(config.sensitive_keys)))

    def test_depth_bounds(self) -> None:
        self.assertEqual(RedactionConfig(max_depth=1).max_depth, 1)
        self.assertEqual(RedactionConfig(max_depth=MAX_DEPTH_LIMIT).max_depth, MAX_DEPTH_LIMIT)

    def test_rejects_invalid(self) -> None:
        bad = [
            {"mask": ""},
            {"mask": "has space"},
            {"mask": "x\n"},
            {"mask": "x" * 65},
            {"mask": 1},
            {"sensitive_keys": "password"},
            {"sensitive_keys": None},
            {"sensitive_keys": ["ok", ""]},
            {"sensitive_keys": ["  "]},
            {"sensitive_keys": ["password\n"]},
            {"sensitive_keys": [" token"]},
            {"sensitive_keys": [1]},
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": MAX_DEPTH_LIMIT + 1},
            {"max_depth": True},
            {"max_depth": 2.0},
            {"max_depth": "3"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionConfig(**kwargs)


class TestRedactJsonLine(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = json.dumps({"z": "ok", "token": "t", "a": {"msg": "to bob@example.com", "n": 1}})
        self.assertEqual(
            redact_json_line(line),
            '{"a":{"msg":"to ' + M + '","n":1},"token":"' + M + '","z":"ok"}',
        )

    def test_empty_object_and_unicode(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")
        self.assertEqual(redact_json_line(' {"msg": "café"} '), '{"msg":"café"}')

    def test_rejects_malformed_lines(self) -> None:
        bad = [
            "",
            "   ",
            "{}\n",
            '{"a": 1}\r',
            '{"a":\n1}',
            "{not json",
            "[]",
            '"text"',
            "null",
            '{"a": 1, "a": 2}',
            '{"a": {"b": 1, "b": 1}}',
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
            '{"a": 1} extra',
            None,
            b"{}",
        ]
        for line in bad:
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_depth_limit_applies_to_lines(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": [[1]]}', RedactionConfig(max_depth=2))
        with self.assertRaises(LogRedactError):
            redact_json_line("[" * 100000 + "]" * 100000)


if __name__ == "__main__":
    unittest.main()
