import unittest

from repo_ready.test_isolation_boundary_checker import (
    NETWORK,
    RULES,
    SLEEP,
    TMP_PATH,
    IsolationFinding,
    check_test_isolation,
    render_report,
)

PATH = "tests/test_sample.py"


def check(source: str) -> list[IsolationFinding]:
    return check_test_isolation({PATH: source})


class TestNetwork(unittest.TestCase):
    def test_requests_get_is_flagged(self) -> None:
        findings = check("import requests\ndef test_a():\n    requests.get('x')\n")
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding.rule, NETWORK)
        self.assertEqual(finding.test, PATH + "::test_a")
        self.assertEqual((finding.line, finding.column), (3, 4))
        self.assertIn("requests.get", finding.detail)

    def test_aliased_module_is_resolved(self) -> None:
        findings = check("import httpx as hx\ndef test_a():\n    hx.Client()\n")
        self.assertEqual([f.detail for f in findings], ["live network call `httpx.Client`"])

    def test_from_import_is_resolved(self) -> None:
        source = "from urllib.request import urlopen\ndef test_a():\n    urlopen('x')\n"
        self.assertEqual([f.rule for f in check(source)], [NETWORK])

    def test_dotted_import_is_resolved(self) -> None:
        source = "import urllib.request\ndef test_a():\n    urllib.request.urlopen('x')\n"
        self.assertEqual([f.rule for f in check(source)], [NETWORK])

    def test_socket_connection_is_flagged(self) -> None:
        source = "import socket\ndef test_a():\n    socket.create_connection(('h', 80))\n"
        self.assertEqual([f.rule for f in check(source)], [NETWORK])

    def test_non_network_helpers_are_ignored(self) -> None:
        source = (
            "import socket, requests\n"
            "def test_a():\n"
            "    socket.gethostname()\n"
            "    requests.exceptions.HTTPError('boom')\n"
        )
        self.assertEqual(check(source), [])

    def test_unimported_local_helper_is_ignored(self) -> None:
        source = "def test_a(client):\n    client.get('/health')\n"
        self.assertEqual(check(source), [])


class TestTmpPath(unittest.TestCase):
    def test_tmp_literal_is_flagged(self) -> None:
        findings = check("def test_a():\n    open('/tmp/out.txt', 'w')\n")
        self.assertEqual([f.rule for f in findings], [TMP_PATH])
        self.assertIn("/tmp/out.txt", findings[0].detail)

    def test_bare_tmp_and_var_tmp_are_flagged(self) -> None:
        source = "def test_a():\n    a = '/tmp'\n    b = '/var/tmp/cache'\n"
        self.assertEqual([f.rule for f in check(source)], [TMP_PATH, TMP_PATH])

    def test_fstring_head_is_flagged(self) -> None:
        source = "def test_a(n):\n    p = f'/tmp/run-{n}.log'\n"
        self.assertEqual([f.rule for f in check(source)], [TMP_PATH])

    def test_lookalike_paths_are_ignored(self) -> None:
        source = "def test_a():\n    a = '/tmpfiles/x'\n    b = 'data/tmp/x'\n    c = '/home/tmp'\n"
        self.assertEqual(check(source), [])

    def test_docstring_is_ignored(self) -> None:
        source = 'def test_a():\n    """/tmp/x is never used."""\n    assert True\n'
        self.assertEqual(check(source), [])

    def test_parametrize_decorator_counts(self) -> None:
        source = (
            "import pytest\n"
            "@pytest.mark.parametrize('p', ['/tmp/a'])\n"
            "def test_a(p):\n"
            "    assert p\n"
        )
        findings = check(source)
        self.assertEqual([(f.rule, f.line) for f in findings], [(TMP_PATH, 2)])


class TestSleep(unittest.TestCase):
    def test_time_sleep_is_flagged(self) -> None:
        findings = check("import time\ndef test_a():\n    time.sleep(0.5)\n")
        self.assertEqual([f.rule for f in findings], [SLEEP])

    def test_from_import_alias_is_resolved(self) -> None:
        findings = check("from time import sleep as nap\ndef test_a():\n    nap(1)\n")
        self.assertEqual([f.detail for f in findings], ["wall-clock sleep `time.sleep`"])

    def test_asyncio_sleep_in_async_test_is_flagged(self) -> None:
        source = "import asyncio\nasync def test_a():\n    await asyncio.sleep(2)\n"
        self.assertEqual([f.rule for f in check(source)], [SLEEP])

    def test_zero_sleep_yield_is_ignored(self) -> None:
        source = "import asyncio\nasync def test_a():\n    await asyncio.sleep(0)\n"
        self.assertEqual(check(source), [])

    def test_unresolved_sleep_name_is_ignored(self) -> None:
        source = "def test_a(fake_clock):\n    fake_clock.sleep(5)\n"
        self.assertEqual(check(source), [])


class TestDiscovery(unittest.TestCase):
    def test_helpers_and_fixtures_are_not_scanned(self) -> None:
        source = (
            "import time\n"
            "def helper():\n"
            "    time.sleep(1)\n"
            "def fixture_path():\n"
            "    return '/tmp/x'\n"
            "SHARED = '/tmp/y'\n"
        )
        self.assertEqual(check(source), [])

    def test_test_class_methods_are_scanned(self) -> None:
        source = (
            "import time\n"
            "class TestThing:\n"
            "    def test_a(self):\n"
            "        time.sleep(1)\n"
            "    def helper(self):\n"
            "        time.sleep(1)\n"
        )
        findings = check(source)
        self.assertEqual([f.test for f in findings], [PATH + "::TestThing::test_a"])

    def test_testcase_subclass_is_scanned(self) -> None:
        source = (
            "import time, unittest\n"
            "class Checks(unittest.TestCase):\n"
            "    def test_a(self):\n"
            "        time.sleep(1)\n"
        )
        self.assertEqual([f.test for f in check(source)], [PATH + "::Checks::test_a"])

    def test_non_test_class_is_ignored(self) -> None:
        source = "import time\nclass Helper:\n    def test_a(self):\n        time.sleep(1)\n"
        self.assertEqual(check(source), [])

    def test_nested_function_inside_test_counts(self) -> None:
        source = (
            "import time\n"
            "def test_a():\n"
            "    def inner():\n"
            "        time.sleep(1)\n"
            "    inner()\n"
        )
        self.assertEqual([f.rule for f in check(source)], [SLEEP])


class TestOrderingAndDeterminism(unittest.TestCase):
    SOURCE = (
        "import time, requests\n"
        "def test_b():\n"
        "    requests.post('x', data='/tmp/a'); time.sleep(1)\n"
        "def test_a():\n"
        "    time.sleep(1)\n"
    )

    def test_findings_sorted_by_path_line_column(self) -> None:
        findings = check_test_isolation({"tests/test_z.py": self.SOURCE, "tests/test_m.py": self.SOURCE})
        keys = [(f.path, f.line, f.column) for f in findings]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(findings[0].path, "tests/test_m.py")
        self.assertEqual(
            [f.rule for f in findings if f.path == "tests/test_m.py"],
            [NETWORK, TMP_PATH, SLEEP, SLEEP],
        )

    def test_repeated_runs_are_identical(self) -> None:
        sources = {"b/test_x.py": self.SOURCE, "a/test_y.py": self.SOURCE}
        self.assertEqual(check_test_isolation(sources), check_test_isolation(dict(reversed(sources.items()))))

    def test_empty_input_yields_nothing(self) -> None:
        self.assertEqual(check_test_isolation({}), [])
        self.assertEqual(check(""), [])

    def test_to_dict_is_json_ready(self) -> None:
        finding = check("import time\ndef test_a():\n    time.sleep(1)\n")[0]
        self.assertEqual(
            finding.to_dict(),
            {
                "path": PATH,
                "test": PATH + "::test_a",
                "rule": SLEEP,
                "line": 3,
                "column": 4,
                "detail": "wall-clock sleep `time.sleep`",
                "suggested_fix": finding.suggested_fix,
            },
        )
        self.assertEqual(RULES, (NETWORK, TMP_PATH, SLEEP))


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_rejected(self) -> None:
        for bad in (None, "def test_a(): pass", [("a.py", "")]):
            with self.assertRaises(TypeError):
                check_test_isolation(bad)  # type: ignore[arg-type]

    def test_non_string_key_or_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_test_isolation({1: ""})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_test_isolation({PATH: b"def test_a(): pass"})  # type: ignore[dict-item]

    def test_bad_paths_rejected(self) -> None:
        for bad in ("", "   ", "/abs/test_a.py", "C:/x/test_a.py", "../test_a.py", "a/../../b.py", "./"):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                check_test_isolation({bad: ""})

    def test_paths_are_normalized(self) -> None:
        findings = check_test_isolation({"tests\\.\\test_a.py": "def test_a():\n    x = '/tmp'\n"})
        self.assertEqual(findings[0].path, "tests/test_a.py")

    def test_duplicate_normalized_paths_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_test_isolation({"tests/test_a.py": "", "tests//test_a.py": ""})

    def test_syntax_error_rejected_with_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "tests/test_bad.py"):
            check_test_isolation({"tests/test_bad.py": "def test_a(:\n"})


class TestRenderReport(unittest.TestCase):
    def test_clean_report(self) -> None:
        report = render_report([])
        self.assertIn("No test crosses the isolation boundary.", report)
        self.assertIn("public repo", report)
        self.assertIn("private repo", report)
        self.assertTrue(report.endswith("-- The Ormas team\n"))

    def test_report_lists_findings_and_counts(self) -> None:
        findings = check("import time\ndef test_a():\n    time.sleep(1)\n    open('/tmp/x')\n")
        report = render_report(findings)
        self.assertIn("2 finding(s) in 1 test(s):", report)
        self.assertIn(f"- `{SLEEP}`: 1", report)
        self.assertIn(f"- `{NETWORK}`: 0", report)
        self.assertIn(f"`{PATH}:3` `{PATH}::test_a` [{SLEEP}]", report)
        self.assertEqual(report, render_report(findings))


if __name__ == "__main__":
    unittest.main()
