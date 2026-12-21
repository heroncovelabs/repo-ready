import textwrap
import unittest

from repo_ready.subprocess_safety_ast_checker import (
    COMMAND_INTERPOLATION,
    MISSING_TIMEOUT,
    RULES,
    SHELL_TRUE,
    SubprocessFinding,
    check_subprocess_safety,
    check_subprocess_sources,
    render_report,
)


def check(source: str, **kwargs: object) -> list[SubprocessFinding]:
    return check_subprocess_safety(textwrap.dedent(source), **kwargs)


def rules(source: str) -> list[str]:
    return [finding.rule for finding in check(source)]


class TestShellTrue(unittest.TestCase):
    def test_shell_true_is_flagged(self) -> None:
        findings = check(
            """
            import subprocess
            subprocess.run("ls", shell=True, timeout=5)
            """
        )
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding.rule, SHELL_TRUE)
        self.assertEqual(finding.severity, "high")
        self.assertEqual(finding.call, "subprocess.run")
        self.assertEqual((finding.line, finding.column), (3, 0))
        self.assertIn("shell=True", finding.message)
        self.assertTrue(finding.message.endswith(finding.suggested_fix + "."))

    def test_shell_false_and_none_are_clean(self) -> None:
        source = """
            import subprocess
            subprocess.run(["ls"], shell=False, timeout=5)
            subprocess.run(["ls"], shell=None, timeout=5)
            subprocess.Popen(["ls"])
            """
        self.assertEqual(check(source), [])

    def test_non_literal_shell_is_flagged(self) -> None:
        findings = check(
            """
            import subprocess
            subprocess.Popen(cmd, shell=use_shell)
            """
        )
        self.assertEqual([f.rule for f in findings], [SHELL_TRUE])
        self.assertIn("non-literal", findings[0].message)

    def test_getoutput_always_uses_a_shell(self) -> None:
        self.assertEqual(
            rules(
                """
                from subprocess import getoutput, getstatusoutput
                getoutput("ls")
                getstatusoutput("ls")
                """
            ),
            [SHELL_TRUE, SHELL_TRUE],
        )


class TestMissingTimeout(unittest.TestCase):
    def test_each_blocking_helper_needs_a_timeout(self) -> None:
        findings = check(
            """
            import subprocess
            subprocess.run(["a"])
            subprocess.call(["b"])
            subprocess.check_call(["c"])
            subprocess.check_output(["d"])
            """
        )
        self.assertEqual([f.rule for f in findings], [MISSING_TIMEOUT] * 4)
        self.assertEqual([f.line for f in findings], [3, 4, 5, 6])
        self.assertTrue(all(f.severity == "medium" for f in findings))

    def test_explicit_timeout_is_clean(self) -> None:
        self.assertEqual(rules("import subprocess\nsubprocess.run(['a'], timeout=30)\n"), [])

    def test_timeout_none_is_flagged(self) -> None:
        findings = check("import subprocess\nsubprocess.run(['a'], timeout=None)\n")
        self.assertEqual([f.rule for f in findings], [MISSING_TIMEOUT])
        self.assertIn("timeout=None", findings[0].message)

    def test_forwarded_kwargs_may_carry_a_timeout(self) -> None:
        self.assertEqual(rules("import subprocess\nsubprocess.run(['a'], **options)\n"), [])

    def test_popen_has_no_timeout_parameter(self) -> None:
        self.assertEqual(rules("import subprocess\nsubprocess.Popen(['a'])\n"), [])


class TestCommandInterpolation(unittest.TestCase):
    def test_fstring_command(self) -> None:
        findings = check(
            """
            import subprocess
            subprocess.run(f"git log {ref}", timeout=5)
            """
        )
        self.assertEqual([f.rule for f in findings], [COMMAND_INTERPOLATION])
        self.assertIn("f-string", findings[0].message)

    def test_percent_format_and_concatenation(self) -> None:
        source = """
            import subprocess
            subprocess.run("rm %s" % path, timeout=5)
            subprocess.run("rm %s %s" % (a, b), timeout=5)
            subprocess.run("rm {}".format(path), timeout=5)
            subprocess.run("rm " + path, timeout=5)
            subprocess.run(args="echo " + name, timeout=5)
            """
        findings = check(source)
        self.assertEqual([f.rule for f in findings], [COMMAND_INTERPOLATION] * 5)
        messages = [f.message for f in findings]
        self.assertIn("%-formatting", messages[0])
        self.assertIn("str.format", messages[2])
        self.assertIn("concatenation", messages[3])

    def test_shlex_quote_sanitizes(self) -> None:
        source = """
            import shlex
            import subprocess
            from shlex import quote as q
            subprocess.run(f"git log {shlex.quote(ref)}", timeout=5)
            subprocess.run("rm %s" % shlex.quote(path), timeout=5)
            subprocess.run("rm {}".format(q(path)), timeout=5)
            subprocess.run("rm " + q(path), timeout=5)
            subprocess.run("echo " + f"{q(name)}", timeout=5)
            """
        self.assertEqual(check(source), [])

    def test_partially_quoted_is_still_flagged(self) -> None:
        self.assertEqual(
            rules(
                """
                import shlex, subprocess
                subprocess.run(f"cp {shlex.quote(src)} {dst}", timeout=5)
                """
            ),
            [COMMAND_INTERPOLATION],
        )

    def test_argument_lists_and_literals_are_clean(self) -> None:
        source = """
            import subprocess
            subprocess.run(["git", "log", ref], timeout=5)
            subprocess.run([f"--ref={ref}"], timeout=5)
            subprocess.run("ls -l", timeout=5)
            subprocess.run(f"ls -l", timeout=5)
            subprocess.run(cmd, timeout=5)
            subprocess.run(prefix + suffix, timeout=5)
            """
        self.assertEqual(check(source), [])

    def test_shell_and_interpolation_combine(self) -> None:
        findings = check(
            """
            import subprocess
            subprocess.check_output(f"grep {pattern} log.txt", shell=True)
            """
        )
        self.assertEqual(
            [f.rule for f in findings], [SHELL_TRUE, MISSING_TIMEOUT, COMMAND_INTERPOLATION]
        )


class TestImportResolution(unittest.TestCase):
    def test_module_alias_and_from_import(self) -> None:
        source = """
            import subprocess as sp
            from subprocess import run as execute, Popen
            sp.run("ls", shell=True, timeout=1)
            execute("ls", shell=True, timeout=1)
            Popen("ls", shell=True)
            """
        findings = check(source)
        self.assertEqual(
            [f.call for f in findings],
            ["subprocess.run", "subprocess.run", "subprocess.Popen"],
        )

    def test_unrelated_names_are_ignored(self) -> None:
        source = """
            import os
            def run(cmd, shell=False):
                return cmd
            run("ls", shell=True)
            os.system("ls")
            other.run("ls", shell=True)
            subprocess.run("ls", shell=True)
            """
        self.assertEqual(check(source), [])

    def test_nested_calls_are_found(self) -> None:
        source = """
            import subprocess
            def build():
                class Runner:
                    def go(self):
                        return [subprocess.call(["x"]) for _ in range(2)]
            """
        findings = check(source)
        self.assertEqual([(f.rule, f.line) for f in findings], [(MISSING_TIMEOUT, 6)])


class TestDeterminismAndOrdering(unittest.TestCase):
    SOURCE = """
        import subprocess
        subprocess.run("b" + x, shell=True); subprocess.run(["a"])
        subprocess.call(f"{y}")
        """

    def test_findings_sorted_by_position_then_rule(self) -> None:
        findings = check(self.SOURCE)
        keys = [(f.line, f.column, f.rule) for f in findings]
        self.assertEqual(
            keys,
            [
                (3, 0, SHELL_TRUE),
                (3, 0, MISSING_TIMEOUT),
                (3, 0, COMMAND_INTERPOLATION),
                (3, 37, MISSING_TIMEOUT),
                (4, 0, MISSING_TIMEOUT),
                (4, 0, COMMAND_INTERPOLATION),
            ],
        )

    def test_repeated_runs_are_identical(self) -> None:
        first = [f.to_dict() for f in check(self.SOURCE)]
        second = [f.to_dict() for f in check(self.SOURCE)]
        self.assertEqual(first, second)

    def test_rules_constant(self) -> None:
        self.assertEqual(RULES, (SHELL_TRUE, MISSING_TIMEOUT, COMMAND_INTERPOLATION))

    def test_to_dict_and_path(self) -> None:
        finding = check("import subprocess\nsubprocess.run(['a'])\n", path="tools/build.py")[0]
        self.assertEqual(
            finding.to_dict(),
            {
                "rule": MISSING_TIMEOUT,
                "severity": "medium",
                "call": "subprocess.run",
                "line": 2,
                "column": 0,
                "message": finding.message,
                "suggested_fix": finding.suggested_fix,
                "path": "tools/build.py",
            },
        )


class TestInvalidInput(unittest.TestCase):
    def test_empty_source_is_clean(self) -> None:
        self.assertEqual(check_subprocess_safety(""), [])

    def test_bytes_source_is_decoded(self) -> None:
        source = b"import subprocess\nsubprocess.run(['a'])\n"
        self.assertEqual([f.rule for f in check_subprocess_safety(source)], [MISSING_TIMEOUT])

    def test_invalid_utf8_bytes(self) -> None:
        with self.assertRaises(ValueError):
            check_subprocess_safety(b"\xff\xfe\x00")

    def test_wrong_source_type(self) -> None:
        for bad in (None, 42, ["import subprocess"], bytearray(b"x")):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                check_subprocess_safety(bad)  # type: ignore[arg-type]

    def test_syntax_error_reports_location(self) -> None:
        with self.assertRaisesRegex(ValueError, r"cannot parse app\.py:1"):
            check_subprocess_safety("def broken(:\n", path="app.py")
        with self.assertRaisesRegex(ValueError, r"cannot parse line 2"):
            check_subprocess_safety("x = 1\ny = (\n")

    def test_bad_path(self) -> None:
        with self.assertRaises(TypeError):
            check_subprocess_safety("", path=3)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_subprocess_safety("", path="   ")

    def test_starred_command_is_not_interpolation(self) -> None:
        self.assertEqual(rules("import subprocess\nsubprocess.run(*argv, timeout=1)\n"), [])

    def test_call_without_arguments(self) -> None:
        self.assertEqual(rules("import subprocess\nsubprocess.Popen()\n"), [])


class TestCheckSources(unittest.TestCase):
    def test_sorted_by_path(self) -> None:
        findings = check_subprocess_sources(
            {
                "pkg/z.py": "import subprocess\nsubprocess.run(['z'])\n",
                "pkg/a.py": "import subprocess\nsubprocess.call(['a'])\n",
                "pkg/clean.py": "print('ok')\n",
            }
        )
        self.assertEqual([f.path for f in findings], ["pkg/a.py", "pkg/z.py"])

    def test_invalid_sources(self) -> None:
        with self.assertRaises(TypeError):
            check_subprocess_sources([("a.py", "")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_subprocess_sources({1: ""})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            check_subprocess_sources({"bad.py": "def (:"})


class TestRenderReport(unittest.TestCase):
    def test_report_with_findings(self) -> None:
        findings = check("import subprocess\nsubprocess.run('ls', shell=True)\n", path="ci/run.py")
        report = render_report(findings, visibility="private", graded=True)
        self.assertIn("Scope: private repo (Graded)", report)
        self.assertIn("2 finding(s):", report)
        self.assertIn("- [high] shell-true at ci/run.py:2:", report)
        self.assertIn("- [medium] missing-timeout at ci/run.py:2:", report)
        self.assertTrue(report.endswith("-- The Ormas team\n"))

    def test_clean_report(self) -> None:
        report = render_report([])
        self.assertIn("Scope: public repo (Not Graded)", report)
        self.assertIn("No unsafe subprocess calls found.", report)
        self.assertNotIn("finding(s)", report)

    def test_report_without_path_uses_line(self) -> None:
        report = render_report(check("import subprocess\nsubprocess.run(['a'])\n"))
        self.assertIn("missing-timeout at line 2:", report)

    def test_report_is_deterministic(self) -> None:
        findings = check("import subprocess\nsubprocess.run(f'{x}', shell=True)\n")
        self.assertEqual(render_report(findings), render_report(list(findings)))

    def test_invalid_report_arguments(self) -> None:
        with self.assertRaises(ValueError):
            render_report([], visibility="internal")
        with self.assertRaises(TypeError):
            render_report([], graded="yes")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_report("findings")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_report([{"rule": SHELL_TRUE}])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
