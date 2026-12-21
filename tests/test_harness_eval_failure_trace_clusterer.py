import json
import unittest

from repo_ready.harness_eval_failure_trace_clusterer import (
    ASSERTION,
    BUCKETS,
    MAX_SIGNATURE_CHARS,
    SCOPE_VIOLATION,
    SETUP,
    SIGNED_BY,
    TIMEOUT,
    UNCLASSIFIED,
    ClusterReport,
    FailureTrace,
    classify_trace,
    cluster_failure_traces,
    cluster_id_for,
    normalize_line,
    traces_from_records,
)

SCOPE_OUTPUT = "scope violation: tests/test_smoke.py is outside allowed paths\n"
TIMEOUT_OUTPUT = "running pytest\nTimeoutError: verifier timed out after 240s\n"
SETUP_OUTPUT = (
    "ERROR collecting tests/test_api.py\n"
    "E   ModuleNotFoundError: No module named 'requests'\n"
    "1 error during collection\n"
)
ASSERTION_OUTPUT = "tests/test_math.py::test_add FAILED\nE   assert 3 == 4\n"


def bucket_of(output: str, **kwargs: object) -> str:
    return classify_trace(FailureTrace("t", output, **kwargs)).bucket  # type: ignore[arg-type]


class TestClassifyTrace(unittest.TestCase):
    def test_each_bucket(self) -> None:
        self.assertEqual(bucket_of(SCOPE_OUTPUT), SCOPE_VIOLATION)
        self.assertEqual(bucket_of(TIMEOUT_OUTPUT), TIMEOUT)
        self.assertEqual(bucket_of(SETUP_OUTPUT), SETUP)
        self.assertEqual(bucket_of(ASSERTION_OUTPUT), ASSERTION)
        self.assertEqual(bucket_of("Segmentation fault\n"), UNCLASSIFIED)

    def test_priority_order(self) -> None:
        self.assertEqual(bucket_of(ASSERTION_OUTPUT + SETUP_OUTPUT), SETUP)
        self.assertEqual(bucket_of(SETUP_OUTPUT + TIMEOUT_OUTPUT), TIMEOUT)
        self.assertEqual(bucket_of(TIMEOUT_OUTPUT + SCOPE_OUTPUT), SCOPE_VIOLATION)

    def test_scope_variants(self) -> None:
        self.assertEqual(bucket_of("modified immutable path pyproject.toml"), SCOPE_VIOLATION)
        self.assertEqual(bucket_of("Scope-Violation in private repo"), SCOPE_VIOLATION)

    def test_setup_variants(self) -> None:
        self.assertEqual(bucket_of("E       fixture 'db' not found"), SETUP)
        self.assertEqual(bucket_of("ERROR at setup of test_query"), SETUP)
        self.assertEqual(bucket_of("sh: 1: pytest: command not found"), SETUP)

    def test_timeout_from_flags(self) -> None:
        result = classify_trace(FailureTrace("t", "partial output", timed_out=True))
        self.assertEqual((result.bucket, result.signature), (TIMEOUT, "timed out"))
        self.assertEqual(bucket_of("partial output", exit_code=124), TIMEOUT)
        self.assertEqual(bucket_of("partial output", exit_code=1), UNCLASSIFIED)

    def test_timeout_flag_does_not_hide_scope_violation(self) -> None:
        self.assertEqual(bucket_of(SCOPE_OUTPUT, timed_out=True), SCOPE_VIOLATION)

    def test_timeout_flag_outranks_setup_text(self) -> None:
        self.assertEqual(bucket_of(SETUP_OUTPUT, timed_out=True), TIMEOUT)

    def test_signature_is_first_matching_line(self) -> None:
        result = classify_trace(FailureTrace("t", ASSERTION_OUTPUT))
        self.assertEqual(result.signature, "E assert <n> == <n>")

    def test_ansi_codes_do_not_block_matching(self) -> None:
        result = classify_trace(FailureTrace("t", "\x1b[31mE   AssertionError\x1b[0m"))
        self.assertEqual((result.bucket, result.signature), (ASSERTION, "E AssertionError"))

    def test_unclassified_signature(self) -> None:
        result = classify_trace(FailureTrace("t", "first\nKilled 9\n\n  \n"))
        self.assertEqual(result.signature, "Killed <n>")
        self.assertEqual(classify_trace(FailureTrace("t", "")).signature, "")


class TestNormalizeLine(unittest.TestCase):
    def test_volatile_details(self) -> None:
        self.assertEqual(
            normalize_line("obj at 0xDEADbeef in /tmp/pytest-7/x.py got 'abc' took 1.5s"),
            "obj at <hex> in <tmp> got <str> took <n>s",
        )

    def test_whitespace_and_truncation(self) -> None:
        self.assertEqual(normalize_line("  a \t b  "), "a b")
        self.assertEqual(len(normalize_line("x" * 1000)), MAX_SIGNATURE_CHARS)


class TestClusterFailureTraces(unittest.TestCase):
    def sample(self) -> list[FailureTrace]:
        return [
            FailureTrace("public-b", "E   assert 1 == 2"),
            FailureTrace("public-a", "E   assert 5 == 9"),
            FailureTrace("private-a", SETUP_OUTPUT),
            FailureTrace("private-b", TIMEOUT_OUTPUT),
            FailureTrace("private-c", SCOPE_OUTPUT),
            FailureTrace("public-c", "E   AssertionError: boom"),
            FailureTrace("public-d", "segfault"),
        ]

    def test_groups_by_bucket_and_signature(self) -> None:
        report = cluster_failure_traces(self.sample())
        self.assertEqual(
            [(c.bucket, c.trace_ids) for c in report.clusters],
            [
                (SCOPE_VIOLATION, ("private-c",)),
                (TIMEOUT, ("private-b",)),
                (SETUP, ("private-a",)),
                (ASSERTION, ("public-a", "public-b")),
                (ASSERTION, ("public-c",)),
                (UNCLASSIFIED, ("public-d",)),
            ],
        )
        self.assertEqual(report.total_traces, 7)
        self.assertEqual(
            report.bucket_counts,
            {SCOPE_VIOLATION: 1, TIMEOUT: 1, SETUP: 1, ASSERTION: 3, UNCLASSIFIED: 1},
        )

    def test_order_independent(self) -> None:
        traces = self.sample()
        self.assertEqual(
            cluster_failure_traces(traces), cluster_failure_traces(list(reversed(traces)))
        )

    def test_cluster_ids_are_stable(self) -> None:
        report = cluster_failure_traces(self.sample())
        for cluster in report.clusters:
            self.assertEqual(cluster.cluster_id, cluster_id_for(cluster.bucket, cluster.signature))
            self.assertRegex(cluster.cluster_id, r"^[0-9a-f]{12}$")
        self.assertEqual(len({c.cluster_id for c in report.clusters}), len(report.clusters))

    def test_empty_input(self) -> None:
        report = cluster_failure_traces([])
        self.assertEqual(report, ClusterReport(()))
        self.assertEqual(report.bucket_counts, dict.fromkeys(BUCKETS, 0))

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cluster_failure_traces([FailureTrace("a", "x"), FailureTrace("a", "y")])

    def test_rejects_non_trace_items(self) -> None:
        with self.assertRaises(TypeError):
            cluster_failure_traces(["not a trace"])  # type: ignore[list-item]

    def test_to_dict_is_json_serialisable(self) -> None:
        payload = cluster_failure_traces(self.sample()).to_dict()
        decoded = json.loads(json.dumps(payload, sort_keys=True))
        self.assertEqual(decoded["total_traces"], 7)
        self.assertEqual(decoded["clusters"][3]["trace_ids"], ["public-a", "public-b"])
        self.assertEqual(decoded["clusters"][3]["size"], 2)

    def test_render_markdown(self) -> None:
        text = cluster_failure_traces(self.sample()).render_markdown()
        self.assertTrue(text.startswith("## Graded verifier failure clusters\n"))
        self.assertIn("7 failed trace(s) in 6 cluster(s).", text)
        self.assertIn("| assertion | 3 |", text)
        self.assertIn("Traces: `public-a`, `public-b`", text)
        self.assertTrue(text.endswith(f"— {SIGNED_BY}\n"))
        self.assertEqual(text, cluster_failure_traces(self.sample()).render_markdown())

    def test_render_markdown_escapes_backticks(self) -> None:
        text = cluster_failure_traces([FailureTrace("a", "boom `x`")]).render_markdown()
        self.assertIn("Signature: `boom 'x'`", text)


class TestFailureTraceValidation(unittest.TestCase):
    def test_invalid_fields(self) -> None:
        with self.assertRaises(ValueError):
            FailureTrace("", "x")
        with self.assertRaises(ValueError):
            FailureTrace("   ", "x")
        with self.assertRaises(ValueError):
            FailureTrace(7, "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FailureTrace("a", b"bytes")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FailureTrace("a", "x", exit_code=True)
        with self.assertRaises(TypeError):
            FailureTrace("a", "x", exit_code="1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FailureTrace("a", "x", timed_out=1)  # type: ignore[arg-type]


class TestTracesFromRecords(unittest.TestCase):
    def test_builds_traces(self) -> None:
        traces = traces_from_records(
            [
                {"id": "public-1", "output": "E assert 0"},
                {"id": "private-1", "output": "", "exit_code": 124, "timed_out": True},
            ]
        )
        self.assertEqual(
            traces,
            [
                FailureTrace("public-1", "E assert 0"),
                FailureTrace("private-1", "", exit_code=124, timed_out=True),
            ],
        )

    def test_rejects_bad_containers(self) -> None:
        with self.assertRaises(TypeError):
            traces_from_records("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            traces_from_records({"id": "a"})  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "record 0"):
            traces_from_records([["id", "a"]])  # type: ignore[list-item]

    def test_rejects_missing_and_unknown_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing 'output'"):
            traces_from_records([{"id": "a"}])
        with self.assertRaisesRegex(ValueError, "unknown keys: exitcode"):
            traces_from_records([{"id": "a", "output": "", "exitcode": 1}])

    def test_propagates_field_validation(self) -> None:
        with self.assertRaises(TypeError):
            traces_from_records([{"id": "a", "output": None}])


if __name__ == "__main__":
    unittest.main()
