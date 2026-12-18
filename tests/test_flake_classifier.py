import dataclasses
import textwrap
import unittest

from repo_ready.flake_classifier import (
    ASSERTION_REGRESSION,
    DEPENDENCY_ERROR,
    ENV_FLAKE,
    MAX_EVIDENCE_CHARS,
    MAX_EVIDENCE_LINES,
    SYNTAX_OR_TYPE,
    TIMEOUT,
    UNKNOWN,
    FailureClassification,
    classify_failure_log,
    failure_fingerprint,
)


def log(text: str) -> str:
    return textwrap.dedent(text)


class TestCategories(unittest.TestCase):
    def test_env_flake(self) -> None:
        result = classify_failure_log(
            log(
                """\
                tests/test_api.py::test_fetch FAILED
                E   ConnectionResetError: [Errno 104] Connection reset by peer
                ===== 1 failed in 0.42s =====
                """
            )
        )
        self.assertEqual(result.category, ENV_FLAKE)
        self.assertEqual(
            result.evidence,
            ("E   ConnectionResetError: [Errno 104] Connection reset by peer",),
        )
        self.assertTrue(result.is_flaky)

    def test_env_flake_port_and_disk(self) -> None:
        for line in (
            "OSError: [Errno 98] Address already in use",
            "OSError: [Errno 28] No space left on device",
            "socket.gaierror: Temporary failure in name resolution",
        ):
            with self.subTest(line=line):
                self.assertEqual(classify_failure_log(line).category, ENV_FLAKE)

    def test_timeout(self) -> None:
        result = classify_failure_log(
            log(
                """\
                tests/test_slow.py::test_job
                +++++ Timeout +++++
                Failed: Timeout >30.0s
                """
            )
        )
        self.assertEqual(result.category, TIMEOUT)
        self.assertEqual(result.evidence, ("+++++ Timeout +++++", "Failed: Timeout >30.0s"))
        self.assertTrue(result.is_flaky)

    def test_dependency_error(self) -> None:
        result = classify_failure_log(
            log(
                """\
                ImportError while importing test module '/repo/tests/test_x.py'.
                E   ModuleNotFoundError: No module named 'yaml'
                """
            )
        )
        self.assertEqual(result.category, DEPENDENCY_ERROR)
        self.assertEqual(len(result.evidence), 2)
        self.assertFalse(result.is_flaky)

    def test_pip_resolution_failure(self) -> None:
        result = classify_failure_log(
            "ERROR: No matching distribution found for foo==9.9\n"
        )
        self.assertEqual(result.category, DEPENDENCY_ERROR)

    def test_syntax_or_type(self) -> None:
        for line in (
            '  File "app.py", line 3\nSyntaxError: invalid syntax',
            "IndentationError: unexpected indent",
            "TypeError: add() takes 2 positional arguments but 3 were given",
            "NameError: name 'foo' is not defined",
            "src/index.ts(4,7): error TS2322: Type 'string' is not assignable",
        ):
            with self.subTest(line=line):
                self.assertEqual(classify_failure_log(line).category, SYNTAX_OR_TYPE)

    def test_assertion_regression(self) -> None:
        result = classify_failure_log(
            log(
                """\
                    def test_total():
                >       assert total([1, 2]) == 4
                E       assert 3 == 4
                E        +  where 3 = total([1, 2])
                tests/test_math.py:5: AssertionError
                """
            )
        )
        self.assertEqual(result.category, ASSERTION_REGRESSION)
        self.assertEqual(
            result.evidence,
            ("E       assert 3 == 4", "tests/test_math.py:5: AssertionError"),
        )
        self.assertFalse(result.is_flaky)

    def test_unrecognised_log_is_unknown(self) -> None:
        result = classify_failure_log("something odd happened\nexit code 2\n")
        self.assertEqual(result, FailureClassification(UNKNOWN, ()))


class TestPriority(unittest.TestCase):
    def test_dependency_beats_downstream_assertion(self) -> None:
        result = classify_failure_log(
            "ModuleNotFoundError: No module named 'x'\nAssertionError: boom\n"
        )
        self.assertEqual(result.category, DEPENDENCY_ERROR)
        self.assertEqual(result.evidence, ("ModuleNotFoundError: No module named 'x'",))

    def test_timeout_beats_connection_error(self) -> None:
        result = classify_failure_log(
            "ConnectionRefusedError: [Errno 111]\nTimeoutError: read timed out\n"
        )
        self.assertEqual(result.category, TIMEOUT)

    def test_syntax_beats_timeout_and_assertion(self) -> None:
        result = classify_failure_log(
            "AssertionError\nTimeoutError\nSyntaxError: invalid syntax\n"
        )
        self.assertEqual(result.category, SYNTAX_OR_TYPE)
        self.assertEqual(result.evidence, ("SyntaxError: invalid syntax",))


class TestEdgeCases(unittest.TestCase):
    def test_empty_and_blank_logs(self) -> None:
        for text in ("", "\n\n", "   \t  \r\n"):
            with self.subTest(text=text):
                self.assertEqual(classify_failure_log(text), FailureClassification(UNKNOWN, ()))

    def test_bytes_are_decoded_with_replacement(self) -> None:
        result = classify_failure_log(b"\xff\xfe AssertionError: bad\n")
        self.assertEqual(result.category, ASSERTION_REGRESSION)
        self.assertEqual(result.evidence, ("�� AssertionError: bad",))

    def test_non_string_input_raises_type_error(self) -> None:
        for value in (None, 42, ["AssertionError"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    classify_failure_log(value)  # type: ignore[arg-type]

    def test_ansi_codes_and_crlf_are_stripped(self) -> None:
        result = classify_failure_log("\x1b[31mE   AssertionError: no\x1b[0m\r\nok\r\n")
        self.assertEqual(result.evidence, ("E   AssertionError: no",))

    def test_evidence_is_capped(self) -> None:
        result = classify_failure_log("AssertionError: x\n" * (MAX_EVIDENCE_LINES + 5))
        self.assertEqual(len(result.evidence), MAX_EVIDENCE_LINES)

    def test_long_lines_are_truncated(self) -> None:
        result = classify_failure_log("AssertionError: " + "x" * 1000)
        (line,) = result.evidence
        self.assertEqual(len(line), MAX_EVIDENCE_CHARS)
        self.assertTrue(line.endswith("..."))

    def test_result_is_frozen(self) -> None:
        result = classify_failure_log("AssertionError")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.category = TIMEOUT  # type: ignore[misc]


class TestSecretRedaction(unittest.TestCase):
    def test_credentials_in_evidence_are_redacted(self) -> None:
        aws_key = "AKIA" + "ABCD" * 4
        gh_token = "ghp_" + "a1B2" * 9
        cases = (
            (f"ConnectionResetError: key {aws_key}", aws_key),
            (f"ConnectionResetError: auth {gh_token}", gh_token),
            ("ConnectionResetError: password=hunter2 retrying", "hunter2"),
            ("ConnectionResetError: API_KEY: 'hunter2'", "hunter2"),
            ("ConnectionResetError: Authorization: Bearer hunter2", "hunter2"),
            ("ConnectionResetError: postgres://app:hunter2@db:5432/x", "hunter2"),
        )
        for line, secret in cases:
            with self.subTest(line=line):
                result = classify_failure_log(line)
                self.assertEqual(result.category, ENV_FLAKE)
                (evidence,) = result.evidence
                self.assertNotIn(secret, evidence)
                self.assertIn("[REDACTED]", evidence)

    def test_redaction_keeps_surrounding_text(self) -> None:
        result = classify_failure_log("AssertionError: token=hunter2 mismatch")
        self.assertEqual(result.evidence, ("AssertionError: token=[REDACTED] mismatch",))


class TestDeterminism(unittest.TestCase):
    def test_classification_is_repeatable(self) -> None:
        text = "E   assert 1 == 2\nConnection refused\nTimeoutError\n" * 3
        first = classify_failure_log(text)
        for _ in range(5):
            self.assertEqual(classify_failure_log(text), first)


class TestFingerprint(unittest.TestCase):
    def test_format_and_stability(self) -> None:
        fp = failure_fingerprint("tests/test_a.py::test_x", "AssertionError: 1 != 2")
        self.assertRegex(fp, r"^[0-9a-f]{16}$")
        self.assertEqual(fp, failure_fingerprint("tests/test_a.py::test_x", "AssertionError: 1 != 2"))

    def test_volatile_details_are_normalised(self) -> None:
        test_id = "tests/test_a.py::test_x"
        pairs = (
            ("took 1.23s", "took 4.56s"),
            ("<Obj at 0x7f00deadbeef>", "<Obj at 0x7f11cafef00d>"),
            ("id 123e4567-e89b-12d3-a456-426614174000", "id 00000000-1111-2222-3333-444444444444"),
            ("wrote /tmp/pytest-1/abc.txt", "wrote /tmp/pytest-9/xyz.txt"),
            ("a   b\n c", "a b c"),
            ("\x1b[31mfail\x1b[0m", "fail"),
        )
        for left, right in pairs:
            with self.subTest(left=left):
                self.assertEqual(
                    failure_fingerprint(test_id, left), failure_fingerprint(test_id, right)
                )

    def test_distinct_inputs_differ(self) -> None:
        base = failure_fingerprint("t::a", "AssertionError: x")
        self.assertNotEqual(base, failure_fingerprint("t::b", "AssertionError: x"))
        self.assertNotEqual(base, failure_fingerprint("t::a", "TypeError: x"))

    def test_field_boundary_is_unambiguous(self) -> None:
        self.assertNotEqual(failure_fingerprint("ab", "c"), failure_fingerprint("a", "bc"))

    def test_empty_inputs_are_accepted(self) -> None:
        self.assertRegex(failure_fingerprint("", ""), r"^[0-9a-f]{16}$")

    def test_non_string_inputs_raise_type_error(self) -> None:
        for args in ((None, "m"), ("t", None), (1, 2)):
            with self.subTest(args=args):
                with self.assertRaises(TypeError):
                    failure_fingerprint(*args)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
