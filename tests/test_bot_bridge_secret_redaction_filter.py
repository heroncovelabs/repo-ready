import unittest

from repo_ready.bot_bridge_secret_redaction_filter import (
    REDACTED,
    is_secret_key,
    redact_log_record,
    redact_structure,
    redact_text,
    redact_trace_lines,
)

# Credential-shaped fixtures are assembled from parts so no full literal appears in source.
FORGE_TOKEN = "ghp" + "_" + "Ab1" * 12
ACCESS_KEY_ID = "AKIA" + "ABCD" * 4
WEB_TOKEN = "eyJ" + "hbGciOiJI" + "." + "eyJzdWIiOi" + "." + "c2lnbmF0dXJl"


class TestIsSecretKey(unittest.TestCase):
    def test_secret_names(self) -> None:
        for key in ("api_key", "X-Api-Key", "access_token", "clientSecret", "password", "Authorization", "sig", "api%5Fkey"):
            with self.subTest(key=key):
                self.assertTrue(is_secret_key(key))

    def test_non_secret_names(self) -> None:
        for key in ("repo", "user", "max_tokens", "token_type", "token_count", "monkey", "", "--"):
            with self.subTest(key=key):
                self.assertFalse(is_secret_key(key))

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            is_secret_key(42)  # type: ignore[arg-type]


class TestRedactText(unittest.TestCase):
    def test_authorization_header_keeps_scheme(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer hunter2"), f"Authorization: Bearer {REDACTED}")
        self.assertEqual(redact_text("authorization=Basic aHVudGVyMg=="), f"authorization=Basic {REDACTED}")
        self.assertEqual(redact_text("Proxy-Authorization: hunter2"), f"Proxy-Authorization: {REDACTED}")

    def test_authorization_header_in_json_text(self) -> None:
        self.assertEqual(
            redact_text('{"Authorization": "Bearer hunter2", "repo": "public repo"}'),
            f'{{"Authorization": "Bearer {REDACTED}", "repo": "public repo"}}',
        )

    def test_standalone_bearer_token(self) -> None:
        self.assertEqual(
            redact_text("sent bearer abc.def-ghi_jkl= to private repo"),
            f"sent bearer {REDACTED} to private repo",
        )

    def test_query_credentials(self) -> None:
        url = "https://bridge.local/hook?repo=public&api_key=hunter2&access_token=s3cret#frag"
        self.assertEqual(
            redact_text(f"GET {url} 200"),
            f"GET https://bridge.local/hook?repo=public&api_key={REDACTED}&access_token={REDACTED}#frag 200",
        )

    def test_query_with_encoded_key_and_empty_value(self) -> None:
        self.assertEqual(redact_text("/sync?api%5Fkey=hunter2&token="), f"/sync?api%5Fkey={REDACTED}&token=")

    def test_url_password(self) -> None:
        self.assertEqual(
            redact_text("cloning https://bridge:hunter2@git.local/private-repo.git"),
            f"cloning https://bridge:{REDACTED}@git.local/private-repo.git",
        )

    def test_assignments(self) -> None:
        self.assertEqual(redact_text("api_key=hunter2 repo=public"), f"api_key={REDACTED} repo=public")
        self.assertEqual(redact_text("password: 'hunter2'"), f"password: '{REDACTED}'")
        self.assertEqual(
            redact_text('{"client_secret": "hunter2", "max_tokens": 512}'),
            f'{{"client_secret": "{REDACTED}", "max_tokens": 512}}',
        )

    def test_token_shapes(self) -> None:
        text = f"trace keys {FORGE_TOKEN} {ACCESS_KEY_ID} {WEB_TOKEN}"
        self.assertEqual(redact_text(text), f"trace keys {REDACTED} {REDACTED} {REDACTED}")

    def test_clean_text_unchanged(self) -> None:
        text = "Graded run for public repo finished; authorization failed is not a secret"
        self.assertEqual(redact_text(text), text)
        self.assertEqual(redact_text(""), "")

    def test_idempotent(self) -> None:
        text = "Authorization: Bearer hunter2 ?token=abc api_key=xyz https://u:pw@host/x"
        once = redact_text(text)
        self.assertEqual(redact_text(once), once)
        self.assertNotIn("hunter2", once)
        self.assertNotIn("xyz", once)

    def test_rejects_non_str(self) -> None:
        for value in (None, b"token=x", 3):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    redact_text(value)  # type: ignore[arg-type]


class TestRedactStructure(unittest.TestCase):
    def test_nested_record(self) -> None:
        record = {
            "event": "bridge.forward",
            "headers": {"Authorization": "Bearer hunter2", "Accept": "application/json"},
            "request": {"url": "https://bridge.local/x?token=abc", "api_key": "hunter2"},
            "usage": {"max_tokens": 512, "token_count": 40},
            "attempts": [{"password": "hunter2"}, "ok", 1, 2.5, True, None],
            "pair": ("secret=abc", 7),
        }
        self.assertEqual(
            redact_structure(record),
            {
                "event": "bridge.forward",
                "headers": {"Authorization": REDACTED, "Accept": "application/json"},
                "request": {"url": f"https://bridge.local/x?token={REDACTED}", "api_key": REDACTED},
                "usage": {"max_tokens": 512, "token_count": 40},
                "attempts": [{"password": REDACTED}, "ok", 1, 2.5, True, None],
                "pair": (f"secret={REDACTED}", 7),
            },
        )

    def test_input_not_mutated(self) -> None:
        record = {"token": "hunter2", "items": ["api_key=x"]}
        redact_structure(record)
        self.assertEqual(record, {"token": "hunter2", "items": ["api_key=x"]})

    def test_empty_and_non_string_secret_values(self) -> None:
        self.assertEqual(
            redact_structure({"token": "", "password": None, "secret": {"inner": "api_key=x"}}),
            {"token": "", "password": None, "secret": {"inner": f"api_key={REDACTED}"}},
        )

    def test_scalars(self) -> None:
        self.assertEqual(redact_structure("token=abc"), f"token={REDACTED}")
        self.assertEqual(redact_structure(5), 5)
        self.assertIsNone(redact_structure(None))

    def test_shared_non_cyclic_reference_allowed(self) -> None:
        shared = {"token": "abc"}
        self.assertEqual(redact_structure([shared, shared]), [{"token": REDACTED}, {"token": REDACTED}])

    def test_cycle_rejected(self) -> None:
        looped: list[object] = []
        looped.append(looped)
        with self.assertRaises(ValueError):
            redact_structure(looped)

    def test_unsupported_types_rejected(self) -> None:
        for value in ({1, 2}, b"bytes", object(), {"ok": {"nested": {1}}}):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    redact_structure(value)

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_structure({1: "x"})


class TestRedactLogRecord(unittest.TestCase):
    def test_returns_dict(self) -> None:
        record = {"level": "info", "msg": "Graded sync for private repo", "access_token": "hunter2"}
        self.assertEqual(
            redact_log_record(record),
            {"level": "info", "msg": "Graded sync for private repo", "access_token": REDACTED},
        )

    def test_rejects_non_mapping(self) -> None:
        for value in (["token=x"], "token=x", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    redact_log_record(value)  # type: ignore[arg-type]

    def test_self_reference_rejected(self) -> None:
        record: dict[str, object] = {}
        record["self"] = record
        with self.assertRaises(ValueError):
            redact_log_record(record)


class TestRedactTraceLines(unittest.TestCase):
    def test_lines(self) -> None:
        lines = ("> POST /bridge?sig=abc", "< 200 OK", "Authorization: Bearer hunter2")
        self.assertEqual(
            redact_trace_lines(iter(lines)),
            [f"> POST /bridge?sig={REDACTED}", "< 200 OK", f"Authorization: Bearer {REDACTED}"],
        )
        self.assertEqual(redact_trace_lines([]), [])

    def test_rejects_single_string_and_non_iterables(self) -> None:
        for value in ("token=x", 5):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    redact_trace_lines(value)  # type: ignore[arg-type]

    def test_rejects_non_str_line(self) -> None:
        with self.assertRaises(TypeError):
            redact_trace_lines(["ok", 3])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
