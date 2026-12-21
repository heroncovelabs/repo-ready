import json
import unittest

from repo_ready.harness_eval_tool_call_trace_auditor import (
    TraceSummary,
    audit_tool_call_trace,
    render_markdown,
)


def call(tool, path=None, **extra):
    record = {"tool": tool, **extra}
    if path is not None:
        record["arguments"] = {"path": path}
    return record


def redundant(*calls):
    return audit_tool_call_trace(list(calls)).redundant_reads


class SummaryTests(unittest.TestCase):
    def test_overall_and_per_tool_counts(self):
        summary = audit_tool_call_trace(
            [
                call("read", "a.py"),
                call("read", "a.py"),
                call("read", "b.py", error="missing"),
                call("edit", "a.py"),
                call("notify", status="failed"),
            ]
        )
        self.assertEqual((summary.calls, summary.errors), (5, 2))
        self.assertEqual((summary.reads, summary.redundant_reads), (3, 1))
        self.assertAlmostEqual(summary.error_rate, 0.4)
        self.assertAlmostEqual(summary.redundant_read_ratio, 1 / 3)
        self.assertEqual([s.tool for s in summary.tools], ["edit", "notify", "read"])
        self.assertEqual(
            summary.tools[2].to_dict(),
            {
                "tool": "read",
                "calls": 3,
                "errors": 1,
                "error_rate": 0.333333,
                "reads": 3,
                "redundant_reads": 1,
                "redundant_read_ratio": 0.333333,
            },
        )
        self.assertEqual(summary.to_dict()["redundant_read_ratio"], 0.333333)

    def test_empty_traces_have_zero_ratios(self):
        for trace in ([], "", "  \n", b"", {"calls": []}):
            with self.subTest(trace=trace):
                summary = audit_tool_call_trace(trace)
                self.assertEqual(summary, TraceSummary())
                self.assertEqual(summary.error_rate, 0.0)
                self.assertEqual(summary.redundant_read_ratio, 0.0)

    def test_error_signals(self):
        failures = (
            {"error": "boom"},
            {"error": {"code": 1}},
            {"is_error": True},
            {"ok": False},
            {"success": False},
            {"status": "Timeout"},
        )
        successes = (
            {},
            {"error": None},
            {"error": ""},
            {"error": False},
            {"is_error": False},
            {"ok": True},
            {"status": "ok"},
        )
        for extra in failures:
            with self.subTest(extra=extra):
                self.assertEqual(audit_tool_call_trace([call("x", **extra)]).errors, 1)
        for extra in successes:
            with self.subTest(extra=extra):
                self.assertEqual(audit_tool_call_trace([call("x", **extra)]).errors, 0)


class RedundantReadTests(unittest.TestCase):
    def test_argument_order_and_encoding_do_not_matter(self):
        first = {"name": "Read", "args": {"path": "a", "limit": 5}}
        second = {"tool_name": "read", "input": '{"limit": 5, "path": "a"}'}
        self.assertEqual(redundant(first, second), 1)

    def test_different_arguments_or_tools_are_not_redundant(self):
        self.assertEqual(redundant(call("read", "a"), call("read", "b")), 0)
        self.assertEqual(redundant(call("read", "a"), call("cat", "a")), 0)

    def test_retry_after_failed_read_is_not_redundant(self):
        failed = call("read", "a", ok=False)
        self.assertEqual(redundant(failed, call("read", "a")), 0)
        self.assertEqual(redundant(failed, call("read", "a"), call("read", "a")), 1)

    def test_write_invalidates_only_overlapping_paths(self):
        cases = (
            ("src/a.py", "src/a.py", 0),
            ("./src/a.py", "src/a.py", 0),
            ("src", "src/a.py", 0),
            (".", "src/a.py", 0),
            ("src/a.py", "src", 0),
            ("src/a.py", "src/b.py", 1),
            ("src", "src2/a.py", 1),
        )
        for read, written, expected in cases:
            with self.subTest(read=read, written=written):
                got = redundant(
                    call("read", read), call("write", written), call("read", read)
                )
                self.assertEqual(got, expected)

    def test_pathless_reads_and_writes_are_conservative(self):
        search = {"tool": "grep", "arguments": {"pattern": "x"}}
        self.assertEqual(redundant(search, call("edit", "a"), search), 0)
        shell = {"tool": "bash", "arguments": {"command": "make"}}
        self.assertEqual(redundant(call("read", "a"), shell, call("read", "a")), 0)

    def test_failed_write_still_invalidates_and_other_tools_do_not(self):
        read = call("read", "a")
        self.assertEqual(redundant(read, call("edit", "a", ok=False), read), 0)
        self.assertEqual(redundant(read, call("notify", "a"), read), 1)

    def test_custom_tool_sets(self):
        trace = [call("Fetch", "a"), call("save", "a"), call("fetch", "a")]
        summary = audit_tool_call_trace(trace, read_tools=["fetch"], write_tools=[])
        self.assertEqual((summary.reads, summary.redundant_reads), (2, 1))
        summary = audit_tool_call_trace(
            trace, read_tools=["fetch"], write_tools=["save"]
        )
        self.assertEqual(summary.redundant_reads, 0)

    def test_invalid_tool_sets(self):
        with self.assertRaises(TypeError):
            audit_tool_call_trace([], read_tools="read")
        with self.assertRaises(ValueError):
            audit_tool_call_trace([], read_tools=["a"], write_tools=["A"])


class InputTests(unittest.TestCase):
    CALLS = [call("read", "a"), call("read", "a", error="x")]

    def test_accepted_forms_agree(self):
        expected = audit_tool_call_trace(self.CALLS)
        lines = "\n".join(json.dumps(c) for c in self.CALLS) + "\n"
        forms = (
            tuple(self.CALLS),
            {"calls": self.CALLS},
            {"tool_calls": self.CALLS},
            json.dumps(self.CALLS),
            json.dumps({"calls": self.CALLS}, indent=2),
            lines,
            lines.encode("utf-8-sig"),
        )
        for form in forms:
            with self.subTest(form=form):
                self.assertEqual(audit_tool_call_trace(form), expected)

    def test_single_line_record_and_unicode_line_separator(self):
        self.assertEqual(audit_tool_call_trace('{"tool": "read"}').calls, 1)
        line = json.dumps(call("read", "a\u2028b"), ensure_ascii=False)
        self.assertEqual(audit_tool_call_trace(f"{line}\n{line}").redundant_reads, 1)

    def test_wrong_types(self):
        for trace in (None, 3, {"calls": "read"}, ["read"]):
            with self.subTest(trace=trace), self.assertRaises(TypeError):
                audit_tool_call_trace(trace)

    def test_invalid_values(self):
        for trace in (
            "not json",
            b"\xff",
            {},
            [{}],
            [{"tool": " "}],
            [{"tool": 5}],
            [{"tool": "read", "arguments": {"x": object()}}],
        ):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                audit_tool_call_trace(trace)

    def test_parse_error_does_not_quote_the_trace(self):
        with self.assertRaises(ValueError) as caught:
            audit_tool_call_trace("hunter2")
        self.assertNotIn("hunter2", str(caught.exception))
        self.assertTrue(caught.exception.__suppress_context__)


class MarkdownTests(unittest.TestCase):
    def test_report_is_exact_and_omits_trace_values(self):
        summary = audit_tool_call_trace(
            [call("read", "secret.txt"), call("read", "secret.txt", error="hunter2")]
        )
        self.assertEqual(
            render_markdown(summary, visibility="private", graded=True),
            "# Tool-call trace summary\n\n"
            "- Repository: private repo\n"
            "- Review: Graded\n"
            "- Calls: 2\n"
            "- Error rate: 50.0% (1/2)\n"
            "- Redundant read ratio: 50.0% (1/2)\n\n"
            "| Tool | Calls | Errors | Error rate | Reads | Redundant reads |\n"
            "| --- | ---: | ---: | ---: | ---: | ---: |\n"
            "| read | 2 | 1 | 50.0% | 2 | 1 |\n\n"
            "Prepared by The Ormas team.\n",
        )

    def test_optional_lines_and_table(self):
        text = render_markdown(TraceSummary())
        self.assertNotIn("Repository", text)
        self.assertNotIn("Review", text)
        self.assertNotIn("| Tool", text)
        text = render_markdown(TraceSummary(), visibility="public", graded=False)
        self.assertIn("public repo", text)
        self.assertIn("Not Graded", text)

    def test_tool_name_cannot_break_table(self):
        text = render_markdown(audit_tool_call_trace([call("a|b\nc")]))
        self.assertIn("| a\\|b c | 1 |", text)

    def test_unknown_visibility(self):
        with self.assertRaises(ValueError):
            render_markdown(TraceSummary(), visibility="internal")


if __name__ == "__main__":
    unittest.main()
