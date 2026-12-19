import io
import re
import unittest

from repo_ready.terminal_summary_card import (
    ANSI_COLORS,
    ANSI_RESET,
    DEFAULT_TITLE,
    MIN_WIDTH,
    CardCheck,
    badge,
    overall_status,
    remediation_commands,
    render_summary_card,
    should_use_color,
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

CHECKS = [
    CardCheck("readme", "pass"),
    CardCheck("lockfile", "warn", "lockfile older than manifest", "pip freeze > requirements.lock"),
    CardCheck("tests", "fail", "3 failing", "pytest -q"),
]


class FakeStream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


class TestCardCheck(unittest.TestCase):
    def test_normalizes_fields(self) -> None:
        check = CardCheck("  tests\t", " FAIL ", "bad\x1b[31mred", "  pytest -q  ")
        self.assertEqual(check.name, "tests")
        self.assertEqual(check.status, "fail")
        self.assertEqual(check.detail, "bad [31mred")
        self.assertEqual(check.remediation, "pytest -q")

    def test_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            CardCheck("x", "ok")
        with self.assertRaises(ValueError):
            CardCheck("  \n ", "pass")
        with self.assertRaises(TypeError):
            CardCheck("x", None)  # type: ignore[arg-type]

    def test_rejects_multiline_remediation(self) -> None:
        for command in ("pytest\nrm -rf /", "echo \x1b[2J", "a\rb"):
            with self.subTest(command=command):
                with self.assertRaises(ValueError):
                    CardCheck("x", "fail", remediation=command)

    def test_from_mapping(self) -> None:
        check = CardCheck.from_mapping({"name": "ci", "status": "Warn"})
        self.assertEqual(check, CardCheck("ci", "warn", "", ""))
        with self.assertRaises(TypeError):
            CardCheck.from_mapping(["ci", "warn"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CardCheck.from_mapping({"status": "pass"})


class TestBadge(unittest.TestCase):
    def test_plain_badges(self) -> None:
        self.assertEqual(badge("pass"), "[PASS]")
        self.assertEqual(badge("WARN"), "[WARN]")
        self.assertEqual(badge("fail"), "[FAIL]")

    def test_colored_badge(self) -> None:
        self.assertEqual(badge("fail", color=True), f"{ANSI_COLORS['fail']}[FAIL]{ANSI_RESET}")

    def test_rejects_unknown_status(self) -> None:
        for status in ("skip", "", None):
            with self.subTest(status=status):
                with self.assertRaises(ValueError):
                    badge(status)  # type: ignore[arg-type]


class TestOverallStatus(unittest.TestCase):
    def test_worst_status_wins(self) -> None:
        self.assertEqual(overall_status(CHECKS), "fail")
        self.assertEqual(overall_status(CHECKS[:2]), "warn")
        self.assertEqual(overall_status(CHECKS[:1]), "pass")

    def test_empty_is_not_pass(self) -> None:
        self.assertEqual(overall_status([]), "warn")


class TestRemediationCommands(unittest.TestCase):
    def test_failures_first_deduplicated_and_pass_ignored(self) -> None:
        checks = [
            CardCheck("a", "warn", remediation="make lint"),
            CardCheck("b", "pass", remediation="echo never"),
            CardCheck("c", "fail", remediation="pytest -q"),
            CardCheck("d", "warn", remediation="make lint"),
            CardCheck("e", "fail"),
            CardCheck("f", "fail", remediation="make build"),
        ]
        self.assertEqual(remediation_commands(checks), ["pytest -q", "make build", "make lint"])

    def test_empty(self) -> None:
        self.assertEqual(remediation_commands([]), [])


class TestRenderSummaryCard(unittest.TestCase):
    def test_exact_plain_output(self) -> None:
        expected = (
            "+--------------------------------------+\n"
            "| Repo readiness    [FAIL] 1/3 passing |\n"
            "+--------------------------------------+\n"
            "| [PASS] readme                        |\n"
            "| [WARN] lockfile  lockfile older t... |\n"
            "| [FAIL] tests     3 failing           |\n"
            "+--------------------------------------+\n"
            "\n"
            "Remediation (copy-paste):\n"
            "  pytest -q\n"
            "  pip freeze > requirements.lock\n"
        )
        self.assertEqual(render_summary_card(CHECKS, width=MIN_WIDTH), expected)

    def test_box_lines_have_constant_width(self) -> None:
        for width in (MIN_WIDTH, 72, 120):
            with self.subTest(width=width):
                card = render_summary_card(CHECKS, width=width)
                box = [line for line in card.splitlines() if line.startswith(("+", "|"))]
                self.assertEqual({len(line) for line in box}, {width})

    def test_color_only_adds_ansi_around_badges(self) -> None:
        plain = render_summary_card(CHECKS)
        colored = render_summary_card(CHECKS, color=True)
        self.assertNotEqual(plain, colored)
        self.assertEqual(ANSI_RE.sub("", colored), plain)
        self.assertIn(f"{ANSI_COLORS['pass']}[PASS]{ANSI_RESET}", colored)
        self.assertNotIn("\x1b", plain)

    def test_remediation_lines_are_never_colored(self) -> None:
        colored = render_summary_card(CHECKS, color=True)
        tail = colored.split("Remediation (copy-paste):\n", 1)[1]
        self.assertEqual(tail, "  pytest -q\n  pip freeze > requirements.lock\n")

    def test_all_passing_has_no_remediation_section(self) -> None:
        card = render_summary_card([CardCheck("readme", "pass", remediation="echo hi")])
        self.assertIn("[PASS] 1/1 passing", card)
        self.assertNotIn("Remediation", card)
        self.assertNotIn("echo hi", card)

    def test_empty_checks(self) -> None:
        card = render_summary_card([], width=MIN_WIDTH)
        self.assertIn("[WARN] 0/0 passing", card)
        self.assertIn("| No checks were run.", card)
        self.assertNotIn("Remediation", card)

    def test_accepts_mappings(self) -> None:
        card = render_summary_card(
            [{"name": "ci", "status": "FAIL", "detail": "missing", "remediation": "repo-ready ci"}]
        )
        self.assertIn("[FAIL] ci  missing", card)
        self.assertTrue(card.endswith("  repo-ready ci\n"))

    def test_title_is_sanitized_and_truncated(self) -> None:
        card = render_summary_card(CHECKS, title="My\x1b[2J" + "x" * 200, width=MIN_WIDTH)
        header = card.splitlines()[1]
        self.assertEqual(len(header), MIN_WIDTH)
        self.assertNotIn("\x1b", card)
        self.assertIn("...", header)

    def test_blank_title_falls_back_to_default(self) -> None:
        self.assertIn(DEFAULT_TITLE, render_summary_card(CHECKS, title="  "))

    def test_long_names_are_truncated(self) -> None:
        card = render_summary_card([CardCheck("n" * 100, "warn", "detail")], width=MIN_WIDTH)
        row = card.splitlines()[3]
        self.assertEqual(len(row), MIN_WIDTH)
        self.assertIn("nnn...", row)

    def test_deterministic(self) -> None:
        self.assertEqual(render_summary_card(CHECKS, color=True), render_summary_card(CHECKS, color=True))

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            render_summary_card("checks")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_summary_card([42])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_summary_card(CHECKS, title=None)  # type: ignore[arg-type]
        for width in (MIN_WIDTH - 1, 72.0, True):
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    render_summary_card(CHECKS, width=width)  # type: ignore[arg-type]


class TestShouldUseColor(unittest.TestCase):
    def test_tty_decides_by_default(self) -> None:
        self.assertTrue(should_use_color(FakeStream(True), {}))
        self.assertFalse(should_use_color(FakeStream(False), {}))

    def test_no_color_wins(self) -> None:
        self.assertFalse(should_use_color(FakeStream(True), {"NO_COLOR": "1", "FORCE_COLOR": "1"}))

    def test_force_color(self) -> None:
        self.assertTrue(should_use_color(FakeStream(False), {"FORCE_COLOR": "1"}))

    def test_empty_values_are_ignored(self) -> None:
        self.assertTrue(should_use_color(FakeStream(True), {"NO_COLOR": ""}))
        self.assertFalse(should_use_color(FakeStream(False), {"FORCE_COLOR": ""}))

    def test_stream_without_isatty(self) -> None:
        self.assertFalse(should_use_color(object(), {}))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
