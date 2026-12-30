import json
import unittest

from repo_ready.d30b_log_redact_058 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_records,
    redact_text,
)

# Token-shaped values are assembled at run time so no literal credential appears in source.
AWS_KEY = "AKIA" + "A" * 16
GH_TOKEN = "gh" + "p" + "_" + "a" * 36
SLACK_TOKEN = "xox" + "b" + "-" + "1" * 12
SK_TOKEN = "sk" + "-" + "b" * 24
BEARER = "Bearer " + "c" * 20


class TestRedactText(unittest.TestCase):
    def test_empty_string_is_unchanged(self):
        self.assertEqual(redact_text(""), "")

    def test_plain_text_is_unchanged(self):
        self.assertEqual(redact_text("request finished in 12ms"), "request finished in 12ms")

    def test_bearer_token_keeps_scheme(self):
        self.assertEqual(redact_text("auth " + BEARER), "auth Bearer " + REDACTED)

    def test_bearer_is_case_insensitive(self):
        self.assertEqual(redact_text("bearer " + "d" * 10), "bearer " + REDACTED)

    def test_short_bearer_word_is_not_a_token(self):
        self.assertEqual(redact_text("Bearer abc"), "Bearer abc")

    def test_url_password_is_redacted_user_and_host_kept(self):
        self.assertEqual(
            redact_text("postgres://admin:hunter2@db.internal/app"),
            "postgres://admin:" + REDACTED + "@db.internal/app",
        )

    def test_aws_key_id(self):
        self.assertEqual(redact_text("key=" + AWS_KEY + " end"), "key=" + REDACTED + " end")

    def test_github_token(self):
        self.assertEqual(redact_text(GH_TOKEN), REDACTED)

    def test_slack_token(self):
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_sk_token(self):
        self.assertEqual(redact_text(SK_TOKEN), REDACTED)

    def test_token_shape_inside_word_is_not_matched(self):
        self.assertEqual(redact_text("task-" + "b" * 24), "task-" + "b" * 24)

    def test_assignment_values_are_redacted(self):
        self.assertEqual(redact_text("api_key=abc123xyz"), "api_key=" + REDACTED)
        self.assertEqual(redact_text('password: "s3cret"'), 'password: "' + REDACTED + '"')
        self.assertEqual(redact_text("token=t0k3n&x=1"), "token=" + REDACTED + "&x=1")

    def test_assignment_name_inside_identifier_is_not_matched(self):
        self.assertEqual(redact_text("my_password_hint=abc"), "my_password_hint=abc")

    def test_email_is_redacted(self):
        self.assertEqual(redact_text("user jane.doe@example.org logged in"), "user " + REDACTED + " logged in")

    def test_email_at_end_with_newline_kept_outside(self):
        self.assertEqual(redact_text("a@b.co\n"), REDACTED + "\n")

    def test_text_with_no_secrets_keeps_length_ordering(self):
        text = "x=1 y=2 z=3"
        self.assertEqual(redact_text(text), text)

    def test_redaction_is_idempotent(self):
        once = redact_text("mail a@b.com " + BEARER)
        self.assertEqual(redact_text(once), once)

    def test_non_string_rejected(self):
        for bad in (None, b"bytes", 12, ["a"], {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)


class TestRedactRecord(unittest.TestCase):
    def test_empty_record(self):
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, paths=()))
        self.assertEqual(result.count, 0)

    def test_plain_record_is_copied_unchanged(self):
        record = {"level": "info", "n": 3, "ok": True, "x": None, "f": 1.5}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertIsNot(result.record, record)
        self.assertEqual(result.paths, ())

    def test_input_is_not_mutated(self):
        record = {"auth": BEARER, "nested": {"email": "a@b.com"}}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_secret_key_value_replaced_entirely(self):
        result = redact_record({"password": "pw", "api_key": "k", "clientSecret": "s", "authorization": "x"})
        self.assertEqual(
            result.record,
            {"password": REDACTED, "api_key": REDACTED, "clientSecret": REDACTED, "authorization": REDACTED},
        )
        self.assertEqual(result.paths, ("/password", "/api_key", "/clientSecret", "/authorization"))

    def test_secret_key_with_none_stays_none(self):
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.paths, ())

    def test_secret_key_with_container_value_is_replaced(self):
        result = redact_record({"credentials": {"user": "u"}})
        self.assertEqual(result.record, {"credentials": REDACTED})
        self.assertEqual(result.paths, ("/credentials",))

    def test_nested_mapping_paths(self):
        result = redact_record({"req": {"headers": {"Authorization": BEARER}, "path": "/x"}})
        self.assertEqual(result.record["req"]["headers"]["Authorization"], REDACTED)
        self.assertEqual(result.record["req"]["path"], "/x")
        self.assertEqual(result.paths, ("/req/headers/Authorization",))

    def test_list_items_redacted_with_index_paths(self):
        result = redact_record({"items": ["ok", "mail a@b.com", {"password": "x"}]})
        self.assertEqual(result.record["items"], ["ok", "mail " + REDACTED, {"password": REDACTED}])
        self.assertEqual(result.paths, ("/items/1", "/items/2/password"))

    def test_tuple_is_walked_and_returned_as_list(self):
        result = redact_record({"t": ("a@b.com",)})
        self.assertEqual(result.record, {"t": [REDACTED]})

    def test_pointer_escaping(self):
        result = redact_record({"a/b": {"c~d": {"token": "x"}}})
        self.assertEqual(result.paths, ("/a~1b/c~0d/token",))

    def test_paths_ordering_is_traversal_order(self):
        result = redact_record({"z": "a@b.com", "a": "a@b.com", "m": {"k": "a@b.com"}})
        self.assertEqual(result.paths, ("/z", "/a", "/m/k"))
        self.assertEqual(result.count, 3)

    def test_value_with_secret_and_email_counts_once(self):
        result = redact_record({"msg": "a@b.com " + BEARER})
        self.assertEqual(result.paths, ("/msg",))
        self.assertEqual(result.record["msg"], REDACTED + " Bearer " + REDACTED)

    def test_large_integer_passes_through(self):
        big = 10**400
        self.assertEqual(redact_record({"n": big}).record, {"n": big})

    def test_non_mapping_record_rejected(self):
        for bad in ([("a", 1)], "text", None, 3, [{}]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)

    def test_non_string_key_rejected_even_when_nested(self):
        with self.assertRaises(TypeError):
            redact_record({1: "x"})
        with self.assertRaises(TypeError):
            redact_record({"a": {2: "x"}})

    def test_unsupported_value_type_rejected(self):
        for bad in (b"bytes", {1, 2}, object()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})
        with self.assertRaises(TypeError):
            redact_record({"v": [1, {2}]})

    def test_circular_reference_rejected(self):
        record: dict = {}
        record["self"] = record
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_circular_list_rejected(self):
        items: list = []
        items.append(items)
        with self.assertRaises(LogRedactError):
            redact_record({"items": items})

    def test_shared_but_acyclic_references_allowed(self):
        shared = {"a@b.com": 1}
        result = redact_record({"x": shared, "y": shared})
        self.assertEqual(result.record["x"], {"a@b.com": 1})

    def test_depth_limit_boundary(self):
        def nest(levels: int) -> dict:
            root: dict = {}
            node = root
            for _ in range(levels):
                child: dict = {}
                node["k"] = child
                node = child
            node["leaf"] = "ok"
            return root

        redact_record(nest(MAX_DEPTH - 1))  # allowed
        with self.assertRaises(LogRedactError):
            redact_record(nest(MAX_DEPTH + 5))


class TestRedactRecords(unittest.TestCase):
    def test_empty_list(self):
        self.assertEqual(redact_records([]), [])

    def test_tuple_input_and_order_preserved(self):
        results = redact_records(({"a": "x@y.com"}, {"b": 1}))
        self.assertEqual([r.record for r in results], [{"a": REDACTED}, {"b": 1}])
        self.assertEqual([r.count for r in results], [1, 0])

    def test_non_sequence_rejected(self):
        for bad in ({"a": 1}, "abc", None, 4):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_records(bad)

    def test_bad_item_reports_index(self):
        with self.assertRaises(TypeError) as ctx:
            redact_records([{}, "not-a-record"])
        self.assertIn("records[1]", str(ctx.exception))

    def test_circular_item_is_value_error(self):
        loop: dict = {}
        loop["x"] = loop
        with self.assertRaises(LogRedactError):
            redact_records([{}, loop])


class TestRedactJsonLine(unittest.TestCase):
    def test_output_has_sorted_keys_and_compact_separators(self):
        line = '{"b": 1, "a": {"token": "t"}}'
        self.assertEqual(redact_json_line(line), '{"a":{"token":"[REDACTED]"},"b":1}')

    def test_output_is_deterministic(self):
        line = '{"z": "a@b.com", "y": [1, 2]}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_redacts_nested_strings(self):
        line = json.dumps({"msg": "login " + BEARER, "who": "jane@x.org"})
        out = json.loads(redact_json_line(line))
        self.assertEqual(out, {"msg": "login Bearer " + REDACTED, "who": REDACTED})

    def test_non_string_rejected(self):
        for bad in (None, b"{}", {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)

    def test_invalid_json_rejected(self):
        for bad in ("", "{", "not json", '{"a": }'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_object_json_rejected(self):
        for bad in ("[]", '"text"', "1", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_empty_object(self):
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_trailing_newline_is_allowed_by_json(self):
        self.assertEqual(redact_json_line('{"a":1}\n'), '{"a":1}')


if __name__ == "__main__":
    unittest.main()
