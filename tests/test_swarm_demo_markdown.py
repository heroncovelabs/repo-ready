import itertools
import unittest

from repo_ready.swarm_demo_markdown import render_status_table

HEADER = "| Step | Status | Cost | Wall (s) |\n| --- | --- | --- | --- |\n"


def row(step, status="done", cost="$0.01", wall="1.5"):
    return {"Step": step, "Status": status, "Cost": cost, "Wall (s)": wall}


class TestRenderStatusTable(unittest.TestCase):
    def test_empty_rows_render_header_only(self) -> None:
        self.assertEqual(render_status_table([]), HEADER)

    def test_rows_are_sorted_by_step(self) -> None:
        rows = [row("verify", "failed", "$0.30", "12"), row("build"), row("plan")]
        self.assertEqual(
            render_status_table(rows),
            HEADER
            + "| build | done | $0.01 | 1.5 |\n"
            + "| plan | done | $0.01 | 1.5 |\n"
            + "| verify | failed | $0.30 | 12 |\n",
        )

    def test_output_is_independent_of_input_order(self) -> None:
        rows = [row("a", "failed"), row("a", "done"), row("b")]
        outputs = {render_status_table(list(p)) for p in itertools.permutations(rows)}
        self.assertEqual(len(outputs), 1)

    def test_does_not_mutate_input(self) -> None:
        rows = [row("b"), row("a|b")]
        render_status_table(rows)
        self.assertEqual(rows, [row("b"), row("a|b")])

    def test_pipes_are_escaped_in_every_column(self) -> None:
        output = render_status_table([row("a|b", "c|d", "e|f", "g|h")])
        self.assertEqual(output, HEADER + "| a\\|b | c\\|d | e\\|f | g\\|h |\n")

    def test_backslash_before_pipe_cannot_unescape_it(self) -> None:
        output = render_status_table([row("a\\|b")])
        self.assertIn("| a\\\\\\|b |", output)

    def test_line_breaks_stay_in_one_row(self) -> None:
        output = render_status_table([row("a\nb", "c\r\nd")])
        self.assertEqual(output, HEADER + "| a b | c d | $0.01 | 1.5 |\n")

    def test_missing_keys_render_empty_cells(self) -> None:
        output = render_status_table([{"Step": "build"}, {"Status": "queued"}])
        self.assertEqual(output, HEADER + "|  | queued |  |  |\n| build |  |  |  |\n")

    def test_extra_keys_are_ignored(self) -> None:
        extra = {**row("build"), "Owner": "nobody"}
        self.assertEqual(render_status_table([extra]), render_status_table([row("build")]))


if __name__ == "__main__":
    unittest.main()
