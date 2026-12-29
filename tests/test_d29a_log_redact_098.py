import json
import math
import unittest

from repo_ready.d29a_log_redact_098 import (
    MAX_DEPTH,
    MAX_INT_MAGNITUDE,
    MAX_NODES,
    REDACTED,
    LogRedactError,
    RedactedRecord,
    RedactionReport,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped samples are assembled at run time so no literal token sits in the source.
SK_TOKEN = "sk-" + "a1B2c3D4e5F6g7H8i9J0"
GH_TOKEN = "gh" + "p_" + "A" * 36
SLACK_TOKEN = "xox" + "b-" + "1" * 12
AWS_KEY = "AK" + "IA" + "ABCDEFGHIJKLMNOP"


class TestRedactTextPatterns(unittest.TestCase):
    def test_bearer_token_is_redacted(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.def-ghi_123"), f"Authorization: Bearer {REDACTED}")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abcdefgh12"), f"bearer {REDACTED}")

    def test_short_bearer_word_is_kept(self) -> None:
        self.assertEqual(redact_text("Bearer token"), "Bearer token")

    def test_sk_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"key={SK_TOKEN} end"), f"key={REDACTED} end")

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(GH_TOKEN), REDACTED)

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"slack {SLACK_TOKEN}"), f"slack {REDACTED}")

    def test_aws_access_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(AWS_KEY), REDACTED)

    def test_short_sk_word_is_kept(self) -> None:
        self.assertEqual(redact_text("task-runner " + "sk" + "-short"), "task-runner " + "sk" + "-short")

    def test_password_assignment_is_redacted(self) -> None:
        self.assertEqual(redact_text("password=hunter2 user=bob"), f"password={REDACTED} user=bob")

    def test_quoted_api_key_json_fragment_is_redacted(self) -> None:
        self.assertEqual(redact_text('{"api_key": "xyz123"}'), f'{{"api_key": "{REDACTED}"}}')

    def test_api_key_with_dash_is_redacted(self) -> None:
        self.assertEqual(redact_text("api-key: zzz999"), f"api-key: {REDACTED}")

    def test_assignment_inside_longer_name_is_kept(self) -> None:
        self.assertEqual(redact_text("mytoken=abc"), "mytoken=abc")

    def test_url_password_is_redacted_and_user_kept(self) -> None:
        self.assertEqual(
            redact_text("postgres://admin:s3cret@db.local/app"),
            f"postgres://admin:{REDACTED}@db.local/app",
        )

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail alice.b+x@example.co.uk now"), f"mail {REDACTED} now")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("GET /health 200 in 3ms"), "GET /health 200 in 3ms")

    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_redaction_is_idempotent(self) -> None:
        text = f"Bearer abcdefgh12 password=pw {SK_TOKEN} bob@example.com postgres://u:p@h/x"
        once = redact_text(text)
        self.assertEqual(redact_text(once), once)
        self.assertNotIn("bob@example.com", once)
        self.assertNotIn(SK_TOKEN, once)

    def test_non_str_text_raises_type_error(self) -> None:
        for bad in (None, b"password=x", 42, ["password=x"]):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


def _nest_dict(levels: int) -> dict:
    value: object = "x"
    for _ in range(levels):
        value = {"k": value}
    return value  # type: ignore[return-value]


class TestRedactRecord(unittest.TestCase):
    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertIsInstance(result, RedactedRecord)
        self.assertEqual(result.record, {})
        self.assertEqual(result.report, RedactionReport(count=0, paths=()))

    def test_secret_key_value_is_replaced_wholesale(self) -> None:
        result = redact_record({"user": "bob", "password": "hunter2", "api_key": 12345})
        self.assertEqual(result.record, {"user": "bob", "password": REDACTED, "api_key": REDACTED})
        self.assertEqual(result.report.paths, ("/api_key", "/password"))
        self.assertEqual(result.report.count, 2)

    def test_secret_key_names_match_compacted_forms(self) -> None:
        for key in ("Authorization", "clientSecret", "access-key", "X_API_KEY", "credentials", "privateKey"):
            with self.subTest(key=key):
                result = redact_record({key: "value"})
                self.assertEqual(result.record[key], REDACTED)

    def test_none_under_secret_key_is_kept(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.report.count, 0)

    def test_scalar_types_under_secret_key_are_redacted(self) -> None:
        result = redact_record({"token": False, "secret": 0, "password": 1.5})
        self.assertEqual(result.record, {"token": REDACTED, "secret": REDACTED, "password": REDACTED})

    def test_secret_context_reaches_nested_values(self) -> None:
        result = redact_record({"auth": {"tokens": ["a", "b"], "label": "x"}})
        self.assertEqual(result.record, {"auth": {"tokens": [REDACTED, REDACTED], "label": "x"}})
        self.assertEqual(result.report.paths, ("/auth/tokens/0", "/auth/tokens/1"))

    def test_nested_string_values_are_pattern_redacted(self) -> None:
        result = redact_record({"req": {"headers": {"x": f"Bearer {'q' * 10}"}}, "msg": "mail a@b.io"})
        self.assertEqual(result.record["req"]["headers"]["x"], f"Bearer {REDACTED}")
        self.assertEqual(result.record["msg"], f"mail {REDACTED}")
        self.assertEqual(result.report.paths, ("/msg", "/req/headers/x"))
        self.assertEqual(result.report.count, 2)

    def test_list_of_strings_paths_use_indexes(self) -> None:
        result = redact_record({"items": ["ok", "a@b.io", ("c@d.io",)]})
        self.assertEqual(result.record, {"items": ["ok", REDACTED, [REDACTED]]})
        self.assertEqual(result.report.paths, ("/items/1", "/items/2/0"))

    def test_pointer_escapes_slash_and_tilde(self) -> None:
        result = redact_record({"a/b": {"c~d": "x@y.io"}})
        self.assertEqual(result.report.paths, ("/a~1b/c~0d",))

    def test_input_is_not_mutated(self) -> None:
        original = {"password": "pw", "nested": {"msg": "bob@example.com"}, "list": ["Bearer abcdefgh1"]}
        snapshot = json.dumps(original, sort_keys=True)
        redact_record(original)
        self.assertEqual(json.dumps(original, sort_keys=True), snapshot)

    def test_result_is_deterministic(self) -> None:
        record = {"z": "a@b.io", "a": {"token": "t"}, "m": ["Bearer abcdefgh1", "b@c.io"]}
        first = redact_record(record)
        second = redact_record(dict(reversed(list(record.items()))))
        self.assertEqual(first.report, second.report)
        self.assertEqual(first.record, second.record)

    def test_redacting_twice_does_not_recount(self) -> None:
        once = redact_record({"password": "pw", "msg": "a@b.io"})
        twice = redact_record(once.record)
        self.assertEqual(twice.record, once.record)
        self.assertEqual(twice.report, RedactionReport(count=0, paths=()))

    def test_empty_containers_are_kept(self) -> None:
        result = redact_record({"a": [], "b": {}, "c": ""})
        self.assertEqual(result.record, {"a": [], "b": {}, "c": ""})
        self.assertEqual(result.report.count, 0)

    def test_boundary_integers_are_accepted(self) -> None:
        result = redact_record({"hi": MAX_INT_MAGNITUDE - 1, "lo": -(MAX_INT_MAGNITUDE - 1), "zero": 0})
        self.assertEqual(result.record, {"hi": MAX_INT_MAGNITUDE - 1, "lo": -(MAX_INT_MAGNITUDE - 1), "zero": 0})

    def test_integer_at_limit_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"n": MAX_INT_MAGNITUDE})
        with self.assertRaises(LogRedactError):
            redact_record({"n": -MAX_INT_MAGNITUDE})

    def test_huge_integer_is_rejected_without_overflow(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"n": 10**400})

    def test_non_finite_floats_are_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"f": bad})

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in (None, [], "password=x", 3, ({"a": 1},)):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            redact_record({"outer": {(1, 2): "x"}})  # type: ignore[dict-item]

    def test_unsupported_value_types_raise_type_error(self) -> None:
        for bad in (set(), {"a"}, b"bytes", object(), frozenset(), [["ok", {1}]]):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(TypeError):
                redact_record({"v": bad})  # type: ignore[dict-item]

    def test_list_holding_list_is_handled_without_hashing(self) -> None:
        result = redact_record({"v": [[1, [2]], [], ""]})
        self.assertEqual(result.record, {"v": [[1, [2]], [], ""]})

    def test_depth_boundary(self) -> None:
        # The outer mapping is level 0 and the innermost scalar sits at level MAX_DEPTH.
        ok: object = "x"
        for _ in range(MAX_DEPTH - 1):
            ok = {"k": ok}
        self.assertEqual(redact_record({"root": ok}).record, {"root": _nest_dict(MAX_DEPTH - 1)})
        deep: object = "x"
        for _ in range(MAX_DEPTH):
            deep = [deep]
        with self.assertRaises(LogRedactError):
            redact_record({"root": deep})

    def test_cyclic_structure_is_rejected(self) -> None:
        cycle: list[object] = []
        cycle.append(cycle)
        with self.assertRaises(LogRedactError):
            redact_record({"c": cycle})

    def test_node_limit(self) -> None:
        many = {f"k{i}": 0 for i in range(MAX_NODES)}
        with self.assertRaises(LogRedactError):
            redact_record(many)

    def test_error_messages_do_not_echo_values(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"password": "hunter2-secret", "n": math.nan})
        self.assertNotIn("hunter2-secret", str(ctx.exception))


class TestRedactJsonLine(unittest.TestCase):
    def test_redacts_and_canonicalises(self) -> None:
        line = '{"msg": "bob@example.com", "password": "pw", "level": "info"}'
        self.assertEqual(
            redact_json_line(line),
            '{"level":"info","msg":"[REDACTED]","password":"[REDACTED]"}',
        )

    def test_same_record_gives_same_line(self) -> None:
        a = redact_json_line('{"b": 1, "a": {"y": 2, "x": 3}}')
        b = redact_json_line('{"a": {"x": 3, "y": 2}, "b": 1}')
        self.assertEqual(a, b)

    def test_output_is_valid_json_object(self) -> None:
        parsed = json.loads(redact_json_line('{"token": "t", "n": 1.5, "ok": true, "z": null}'))
        self.assertEqual(parsed, {"n": 1.5, "ok": True, "token": REDACTED, "z": None})

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_invalid_json_raises(self) -> None:
        for bad in ("", "{", "not json", '{"a": 1} trailing', "[1, 2]", '"str"', "42", "null"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_nan_and_infinity_constants_are_rejected(self) -> None:
        for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_duplicate_keys_are_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": 1, "a": 2}')

    def test_huge_integer_text_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"n": ' + "9" * 5000 + "}")

    def test_out_of_range_integer_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"n": ' + str(MAX_INT_MAGNITUDE) + "}")

    def test_deep_nesting_is_rejected(self) -> None:
        line = '{"a": ' + "[" * 5000 + "]" * 5000 + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_non_str_line_raises_type_error(self) -> None:
        for bad in (None, b"{}", {"a": 1}, 1):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]


class TestReportAndTypes(unittest.TestCase):
    def test_report_defaults(self) -> None:
        self.assertEqual(RedactionReport(), RedactionReport(count=0, paths=()))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))

    def test_report_is_frozen(self) -> None:
        report = RedactionReport()
        with self.assertRaises(AttributeError):
            report.count = 5  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
