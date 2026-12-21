import dataclasses
import signal
import unittest

from repo_ready.harness_eval_exit_code_classifier import (
    ASSERTION_FAILURE,
    CATEGORIES,
    COLLECTION_ERROR,
    GREEN,
    RUNTIME_UNAVAILABLE,
    TIMEOUT,
    ExitCodeClassification,
    classify_exit_code,
)


class TestCategories(unittest.TestCase):
    def test_zero_is_green(self) -> None:
        result = classify_exit_code(0)
        self.assertEqual(result.category, GREEN)
        self.assertTrue(result.is_green)
        self.assertEqual(result.exit_code, 0)

    def test_one_is_assertion_failure(self) -> None:
        result = classify_exit_code(1)
        self.assertEqual(result.category, ASSERTION_FAILURE)
        self.assertFalse(result.is_green)

    def test_collection_error_codes(self) -> None:
        for code in (2, 3, 4, 5):
            with self.subTest(code=code):
                self.assertEqual(classify_exit_code(code).category, COLLECTION_ERROR)

    def test_timeout_command_exit_code(self) -> None:
        self.assertEqual(classify_exit_code(124).category, TIMEOUT)

    def test_runtime_unavailable_codes(self) -> None:
        for code in (126, 127):
            with self.subTest(code=code):
                self.assertEqual(classify_exit_code(code).category, RUNTIME_UNAVAILABLE)

    def test_negative_timeout_signals(self) -> None:
        for sig in (signal.SIGKILL, signal.SIGTERM, signal.SIGALRM):
            with self.subTest(sig=sig.name):
                result = classify_exit_code(-int(sig))
                self.assertEqual(result.category, TIMEOUT)
                self.assertIn(sig.name, result.reason)

    def test_shell_encoded_timeout_signals(self) -> None:
        for sig in (signal.SIGKILL, signal.SIGTERM, signal.SIGALRM):
            with self.subTest(sig=sig.name):
                result = classify_exit_code(128 + int(sig))
                self.assertEqual(result.category, TIMEOUT)
                self.assertIn(sig.name, result.reason)

    def test_every_category_is_reachable(self) -> None:
        seen = {classify_exit_code(code).category for code in (0, 1, 2, 124, 127)}
        self.assertEqual(seen, set(CATEGORIES))


class TestTimedOutFlag(unittest.TestCase):
    def test_flag_overrides_exit_code(self) -> None:
        for code in (0, 1, 2, 127, -int(signal.SIGKILL)):
            with self.subTest(code=code):
                result = classify_exit_code(code, timed_out=True)
                self.assertEqual(result.category, TIMEOUT)
                self.assertEqual(result.exit_code, code)

    def test_flag_still_validates_exit_code(self) -> None:
        with self.assertRaises(ValueError):
            classify_exit_code(999, timed_out=True)

    def test_flag_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            classify_exit_code(0, timed_out=1)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_non_int_raises_type_error(self) -> None:
        for value in (None, "0", 0.0, b"0", [0]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    classify_exit_code(value)  # type: ignore[arg-type]

    def test_bool_raises_type_error(self) -> None:
        for value in (True, False):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    classify_exit_code(value)

    def test_out_of_range_raises_value_error(self) -> None:
        for code in (256, 1000, -65, -1000):
            with self.subTest(code=code):
                with self.assertRaises(ValueError):
                    classify_exit_code(code)

    def test_unrecognised_codes_raise_value_error(self) -> None:
        for code in (6, 42, 125, 128, 255, -int(signal.SIGINT), 128 + int(signal.SIGSEGV)):
            with self.subTest(code=code):
                with self.assertRaisesRegex(ValueError, "unrecognised exit code"):
                    classify_exit_code(code)


class TestResultShape(unittest.TestCase):
    def test_result_is_frozen(self) -> None:
        result = classify_exit_code(0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.category = TIMEOUT  # type: ignore[misc]

    def test_reason_is_non_empty_text(self) -> None:
        for code in (0, 1, 2, 3, 4, 5, 124, 126, 127, -9):
            with self.subTest(code=code):
                self.assertTrue(classify_exit_code(code).reason.strip())

    def test_deterministic(self) -> None:
        codes = (0, 1, 2, 5, 124, 126, 127, -15, 137)
        first = [classify_exit_code(code) for code in codes]
        second = [classify_exit_code(code) for code in codes]
        self.assertEqual(first, second)
        self.assertEqual(
            first[0], ExitCodeClassification(GREEN, 0, "all tests passed")
        )


if __name__ == "__main__":
    unittest.main()
