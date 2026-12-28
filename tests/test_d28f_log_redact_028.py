import json
import unittest

from repo_ready.d28f_log_redact_028 import (
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_json_lines,
    redact_record,
    redact_text,
)

# Token-shaped values are assembled from parts so no realistic secret literal lives in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234-abcd" * 2
OPENAI_KEY = "sk-" + "Zz9" * 8


class TestRedactText(unittest.TestCase):
    def test_bearer_token_keeps_scheme(self) -> None:
        self.assertEqual(
            redact_text("Authorization: Bearer abc.def-ghi=="),
            ("Authorization: Bearer " + REDACTED, ("bearer-token",)),
        )
        self.assertEqual(redact_text("bearer   hunter2")[0], "bearer   " + REDACTED)

    def test_api_key_shapes(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, OPENAI_KEY):
            with self.subTest(key=key):
                text, rules = redact_text(f"using {key} now")
                self.assertEqual(text, f"using {REDACTED} now")
                self.assertEqual(rules, ("api-key",))

    def test_short_lookalikes_are_untouched(self) -> None:
        for text in ("AKIA1234", "sk-short", "ghp_abc", "skip-the-line"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (text, ()))

    def test_url_credentials_keep_user_and_host(self) -> None:
        text, rules = redact_text("connect postgres://admin:hunter2@db.internal:5432/app")
        self.assertEqual(text, f"connect postgres://admin:{REDACTED}@db.internal:5432/app")
        self.assertEqual(rules, ("url-credential",))

    def test_credential_assignments(self) -> None:
        text, rules = redact_text("login password=hunter2 api_key: abc123, token=xyz&next=1")
        self.assertEqual(text, f"login password={REDACTED} api_key: {REDACTED}, token={REDACTED}&next=1")
        self.assertEqual(rules, ("credential-assignment",))

    def test_email_addresses(self) -> None:
        text, rules = redact_text("from alice.smith+logs@example.co.uk to bob@example.com")
        self.assertEqual(text, f"from {REDACTED} to {REDACTED}")
        self.assertEqual(rules, ("email",))

    def test_multiple_rules_in_fixed_order(self) -> None:
        text, rules = redact_text(f"bob@example.com sent Bearer t0k with {AWS_KEY}")
        self.assertEqual(text, f"{REDACTED} sent Bearer {REDACTED} with {REDACTED}")
        self.assertEqual(rules, ("bearer-token", "api-key", "email"))

    def test_already_redacted_value_is_not_counted_twice(self) -> None:
        text, rules = redact_text(f"api_key={OPENAI_KEY}")
        self.assertEqual(text, f"api_key={REDACTED}")
        self.assertEqual(rules, ("api-key",))

    def test_custom_placeholder(self) -> None:
        self.assertEqual(redact_text("password=hunter2", "***"), ("password=***", ("credential-assignment",)))

    def test_empty_and_clean_text(self) -> None:
        self.assertEqual(redact_text(""), ("", ()))
        self.assertEqual(redact_text("request finished in 12ms"), ("request finished in 12ms", ()))

    def test_idempotent(self) -> None:
        once, _ = redact_text(f"Bearer abc password=hunter2 x@example.com {AWS_KEY}")
        self.assertEqual(redact_text(once), (once, ()))

    def test_rejects_bad_arguments(self) -> None:
        for args in ((None,), (b"bytes",), (3,), ("text", ""), ("text", None)):
            with self.subTest(args=args), self.assertRaises(LogRedactError):
                redact_text(*args)


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": "user bob@example.com logged in",
            "level": "info",
            "password": "hunter2",
            "http": {"headers": {"Authorization": "Bearer abc", "Accept": "*/*"}, "status": 200},
            "tags": ["ok", f"key {AWS_KEY}"],
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(
            result.record,
            {
                "http": {"headers": {"Accept": "*/*", "Authorization": REDACTED}, "status": 200},
                "level": "info",
                "msg": f"user {REDACTED} logged in",
                "password": REDACTED,
                "tags": ["ok", f"key {REDACTED}"],
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("/http/headers/Authorization", "secret-key"),
                Redaction("/msg", "email"),
                Redaction("/password", "secret-key"),
                Redaction("/tags/1", "api-key"),
            ),
        )
        self.assertTrue(result.changed)

    def test_does_not_mutate_input(self) -> None:
        record = {"token": "hunter2", "nested": {"secret": "s"}}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_output_keys_are_sorted_and_deterministic(self) -> None:
        first = redact_record({"b": 1, "a": {"z": 1, "y": 2}})
        second = redact_record({"a": {"y": 2, "z": 1}, "b": 1})
        self.assertEqual(list(first.record), ["a", "b"])
        self.assertEqual(list(first.record["a"]), ["y", "z"])
        self.assertEqual(first, second)

    def test_secret_key_variants(self) -> None:
        keys = ("api_key", "apiKey", "X-Api-Key", "client_secret", "session-token", "Cookie", "PASSWD", "aws_credentials")
        for key in keys:
            with self.subTest(key=key):
                self.assertEqual(redact_record({key: "v"}).record, {key: REDACTED})

    def test_secret_key_redacts_containers_and_numbers(self) -> None:
        result = redact_record({"credentials": {"user": "u", "pass": "p"}, "pin_token": 1234})
        self.assertEqual(result.record, {"credentials": REDACTED, "pin_token": REDACTED})

    def test_secret_key_with_null_value_is_kept(self) -> None:
        result = redact_record({"password": None})
        self.assertEqual(result.record, {"password": None})
        self.assertFalse(result.changed)

    def test_scalars_pass_through(self) -> None:
        record = {"ok": True, "count": 0, "ratio": 0.5, "none": None, "empty": "", "list": []}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.redactions, ())

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))

    def test_tuples_become_lists(self) -> None:
        self.assertEqual(redact_record({"items": ("a", ("b",))}).record, {"items": ["a", ["b"]]})

    def test_json_pointer_escaping(self) -> None:
        result = redact_record({"a/b": {"c~d": "x@example.com"}})
        self.assertEqual(result.redactions, (Redaction("/a~1b/c~0d", "email"),))

    def test_extra_secret_keys_and_placeholder(self) -> None:
        policy = RedactionPolicy(placeholder="<hidden>", extra_secret_keys=frozenset({"SSN", "card-number"}))
        result = redact_record({"ssn": "123", "cardNumber": "4111", "note": "password=hunter2"}, policy)
        self.assertEqual(result.record, {"cardNumber": "<hidden>", "note": "password=<hidden>", "ssn": "<hidden>"})

    def test_max_depth_boundary(self) -> None:
        policy = RedactionPolicy(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": {"c": 1}}}, policy).record, {"a": {"b": {"c": 1}}})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": {"c": {}}}}, policy)
        with self.assertRaises(LogRedactError):
            redact_record({"a": [[[]]]}, policy)
        self.assertEqual(redact_record({}, RedactionPolicy(max_depth=1)).record, {})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, RedactionPolicy(max_depth=1))

    def test_rejects_malformed_records(self) -> None:
        bad = (
            None,
            [],
            "{}",
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"a": object()},
            {"password": object()},
        )
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_bad_policy_argument(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"placeholder": "x"})


class TestRedactionPolicy(unittest.TestCase):
    def test_normalizes_extra_keys(self) -> None:
        policy = RedactionPolicy(extra_secret_keys=["Card-Number", "SSN"])
        self.assertEqual(policy.extra_secret_keys, frozenset({"cardnumber", "ssn"}))

    def test_rejects_invalid_options(self) -> None:
        bad = (
            {"placeholder": ""},
            {"placeholder": "  "},
            {"placeholder": "a\nb"},
            {"placeholder": None},
            {"extra_secret_keys": "ssn"},
            {"extra_secret_keys": 5},
            {"extra_secret_keys": frozenset({""})},
            {"extra_secret_keys": frozenset({"--"})},
            {"extra_secret_keys": [3]},
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": True},
            {"max_depth": 2.0},
        )
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionPolicy(**kwargs)


class TestRedactJsonLines(unittest.TestCase):
    def test_line_is_canonical_json(self) -> None:
        line = '{"msg": "hi bob@example.com", "level": "info", "token": "hunter2", "n": 1}'
        self.assertEqual(
            redact_json_line(line),
            '{"level":"info","msg":"hi [REDACTED]","n":1,"token":"[REDACTED]"}',
        )

    def test_unicode_is_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "caf\\u00e9"}'), '{"msg":"café"}')

    def test_rejects_malformed_lines(self) -> None:
        bad = ("", "   ", "{not json", "[1, 2]", '"text"', "null", '{"a": NaN}', '{"a": Infinity}', '{"a": 1, "a": 2}', None, 7)
        for line in bad:
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_lines_preserve_order_and_skip_blanks(self) -> None:
        lines = ['{"b": "password=hunter2"}', "", "  \n", '{"a": 1}']
        self.assertEqual(redact_json_lines(lines), ['{"b":"password=[REDACTED]"}', '{"a":1}'])
        self.assertEqual(redact_json_lines(iter(lines)), redact_json_lines(lines))

    def test_empty_input(self) -> None:
        self.assertEqual(redact_json_lines([]), [])

    def test_error_reports_line_number(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"^line 3: invalid JSON"):
            redact_json_lines(['{"a": 1}', "", "{oops"])
        with self.assertRaisesRegex(LogRedactError, r"^line 1: line must be a string"):
            redact_json_lines([None])

    def test_rejects_non_iterable_input(self) -> None:
        for lines in ('{"a": 1}', None, 5):
            with self.subTest(lines=lines), self.assertRaises(LogRedactError):
                redact_json_lines(lines)

    def test_policy_is_applied(self) -> None:
        policy = RedactionPolicy(placeholder="***")
        self.assertEqual(redact_json_lines(['{"secret": 1}'], policy), ['{"secret":"***"}'])


if __name__ == "__main__":
    unittest.main()
