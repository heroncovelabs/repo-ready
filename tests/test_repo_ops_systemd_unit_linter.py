import unittest

from repo_ready.repo_ops_systemd_unit_linter import (
    HARDENING_DIRECTIVES,
    SystemdUnitFinding,
    lint_systemd_unit,
    lint_systemd_units,
)

HARDENED_SERVICE = """\
# Graded worker for a public repo
[Unit]
Description=Graded worker

[Service]
ExecStart=/usr/bin/worker
User=worker
Restart=on-failure
RestartSec=5
NoNewPrivileges=yes
PrivateTmp=true
ProtectSystem=strict
ProtectHome=read-only
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
RestrictSUIDSGID=yes

[Install]
WantedBy=multi-user.target
"""

GOOD_TIMER = """\
[Unit]
Description=Nightly private repo sync

[Timer]
OnCalendar=daily
Persistent=true

[Install]
WantedBy=timers.target
"""


def codes(findings: list[SystemdUnitFinding]) -> list[str]:
    return [finding.code for finding in findings]


class ServiceTests(unittest.TestCase):
    def test_hardened_service_is_clean(self) -> None:
        self.assertEqual(lint_systemd_unit("worker.service", HARDENED_SERVICE), [])

    def test_bare_service_reports_everything_in_order(self) -> None:
        findings = lint_systemd_unit("bare.service", "[Service]\nExecStart=/bin/true\n")
        self.assertEqual(
            codes(findings),
            ["missing-restart", "runs-as-root"]
            + ["missing-hardening"] * len(HARDENING_DIRECTIVES),
        )
        self.assertEqual(
            [finding.directive for finding in findings[2:]], list(HARDENING_DIRECTIVES)
        )
        self.assertTrue(all(finding.line is None for finding in findings))

    def test_missing_service_section(self) -> None:
        findings = lint_systemd_unit("x.service", "[Unit]\nDescription=x\n")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "missing-section")
        self.assertEqual(findings[0].severity, "error")
        self.assertEqual(findings[0].directive, "[Service]")

    def test_restart_no_is_reported_with_line(self) -> None:
        text = HARDENED_SERVICE.replace("Restart=on-failure", "Restart=no")
        findings = lint_systemd_unit("worker.service", text)
        self.assertEqual(codes(findings), ["missing-restart"])
        self.assertEqual(findings[0].line, 8)
        self.assertEqual(findings[0].severity, "warning")

    def test_oneshot_service_needs_no_restart(self) -> None:
        text = HARDENED_SERVICE.replace("Restart=on-failure\nRestartSec=5\n", "Type=oneshot\n")
        self.assertEqual(lint_systemd_unit("job.service", text), [])

    def test_restart_without_restart_sec(self) -> None:
        text = HARDENED_SERVICE.replace("RestartSec=5\n", "")
        findings = lint_systemd_unit("worker.service", text)
        self.assertEqual(codes(findings), ["missing-restart-sec"])
        self.assertEqual(findings[0].severity, "info")

    def test_root_user_is_reported(self) -> None:
        text = HARDENED_SERVICE.replace("User=worker", "User=root")
        findings = lint_systemd_unit("worker.service", text)
        self.assertEqual(codes(findings), ["runs-as-root"])
        self.assertEqual(findings[0].line, 7)

    def test_dynamic_user_counts_as_non_root(self) -> None:
        text = HARDENED_SERVICE.replace("User=worker", "DynamicUser=yes")
        self.assertEqual(lint_systemd_unit("worker.service", text), [])

    def test_weak_hardening_values(self) -> None:
        text = (
            HARDENED_SERVICE.replace("PrivateTmp=true", "PrivateTmp=no")
            .replace("ProtectSystem=strict", "ProtectSystem=false")
            .replace("ProtectHome=read-only", "ProtectHome=bogus")
        )
        findings = lint_systemd_unit("worker.service", text)
        self.assertEqual(codes(findings), ["weak-hardening"] * 3)
        self.assertEqual(
            [(f.directive, f.line) for f in findings],
            [("PrivateTmp", 11), ("ProtectSystem", 12), ("ProtectHome", 13)],
        )

    def test_boolean_spellings_are_case_insensitive(self) -> None:
        text = HARDENED_SERVICE.replace("NoNewPrivileges=yes", "NoNewPrivileges=On")
        self.assertEqual(lint_systemd_unit("worker.service", text), [])

    def test_last_assignment_wins_and_empty_resets(self) -> None:
        text = HARDENED_SERVICE + "[Service]\nPrivateTmp=no\nPrivateTmp=yes\nUser=\n"
        findings = lint_systemd_unit("worker.service", text)
        self.assertEqual(codes(findings), ["runs-as-root"])
        self.assertEqual(findings[0].line, 24)

    def test_comments_and_continuations(self) -> None:
        text = HARDENED_SERVICE.replace(
            "ExecStart=/usr/bin/worker", "; comment\nExecStart=/usr/bin/worker \\\n  --flag"
        )
        self.assertEqual(lint_systemd_unit("worker.service", text), [])


class TimerTests(unittest.TestCase):
    def test_good_timer_is_clean(self) -> None:
        self.assertEqual(lint_systemd_unit("sync.timer", GOOD_TIMER), [])

    def test_missing_timer_section(self) -> None:
        findings = lint_systemd_unit("sync.timer", "[Unit]\nDescription=x\n")
        self.assertEqual(codes(findings), ["missing-section"])
        self.assertEqual(findings[0].directive, "[Timer]")

    def test_missing_trigger(self) -> None:
        text = GOOD_TIMER.replace("OnCalendar=daily\n", "")
        findings = lint_systemd_unit("sync.timer", text)
        self.assertEqual(codes(findings), ["missing-trigger"])
        self.assertEqual(findings[0].severity, "error")

    def test_monotonic_trigger_needs_no_persistent(self) -> None:
        text = GOOD_TIMER.replace("OnCalendar=daily\nPersistent=true\n", "OnBootSec=5min\n")
        self.assertEqual(lint_systemd_unit("sync.timer", text), [])

    def test_calendar_without_persistent(self) -> None:
        text = GOOD_TIMER.replace("Persistent=true", "Persistent=false")
        findings = lint_systemd_unit("sync.timer", text)
        self.assertEqual(codes(findings), ["missing-persistent"])
        self.assertEqual(findings[0].line, 6)

    def test_missing_wanted_by(self) -> None:
        text = GOOD_TIMER.replace("WantedBy=timers.target\n", "")
        self.assertEqual(codes(lint_systemd_unit("sync.timer", text)), ["missing-wanted-by"])


class BatchAndOutputTests(unittest.TestCase):
    def test_units_are_linted_in_sorted_order(self) -> None:
        findings = lint_systemd_units(
            {"z.timer": "[Timer]\n", "a.service": HARDENED_SERVICE.replace("RestartSec=5\n", "")}
        )
        self.assertEqual(
            [(f.unit, f.code) for f in findings],
            [
                ("a.service", "missing-restart-sec"),
                ("z.timer", "missing-trigger"),
                ("z.timer", "missing-wanted-by"),
            ],
        )

    def test_empty_mapping(self) -> None:
        self.assertEqual(lint_systemd_units({}), [])

    def test_to_dict(self) -> None:
        finding = lint_systemd_unit("sync.timer", "[Timer]\nOnCalendar=daily\n")[0]
        self.assertEqual(
            finding.to_dict(),
            {
                "code": "missing-persistent",
                "severity": "info",
                "unit": "sync.timer",
                "directive": "Persistent",
                "message": "calendar timer skips runs missed while the machine was off",
                "line": None,
            },
        )

    def test_deterministic(self) -> None:
        first = lint_systemd_unit("w.service", "[Service]\n")
        self.assertEqual(first, lint_systemd_unit("w.service", "[Service]\n"))


class InvalidInputTests(unittest.TestCase):
    def test_non_string_arguments(self) -> None:
        with self.assertRaises(TypeError):
            lint_systemd_unit(1, "")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lint_systemd_unit("a.service", b"[Service]")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lint_systemd_units([("a.service", "")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lint_systemd_units({1: ""})  # type: ignore[dict-item]

    def test_unsupported_names(self) -> None:
        for name in ("a.socket", "service", ".service", "a.service.bak", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                lint_systemd_unit(name, "")

    def test_malformed_syntax(self) -> None:
        for text in (
            "ExecStart=/bin/true\n",
            "[Service\n",
            "[]\n",
            "[Service]\nnot an assignment\n",
            "[Service]\n=value\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                lint_systemd_unit("a.service", text)

    def test_error_message_hides_content(self) -> None:
        with self.assertRaises(ValueError) as caught:
            lint_systemd_unit("a.service", "[Service]\nhunter2\n")
        self.assertNotIn("hunter2", str(caught.exception))
        self.assertIn("line 2", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
