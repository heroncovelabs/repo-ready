import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.scan import ENV_DYNAMIC_ID, ENV_UNDOCUMENTED_ID, NETWORK_ID, scan_repository


class ScanTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")

    def findings(self) -> dict[str, list]:
        result: dict[str, list] = {}
        for finding in scan_repository(self.root):
            result.setdefault(finding.id, []).append(finding)
        return result

    def network_evidence(self) -> tuple[str, ...]:
        found = self.findings().get(NETWORK_ID, [])
        return found[0].evidence if found else ()

    def undocumented(self) -> dict[str, tuple[str, ...]]:
        out = {}
        for finding in self.findings().get(ENV_UNDOCUMENTED_ID, []):
            out[finding.message.split()[2]] = finding.evidence
        return out


class TestNetworkPython(ScanTestCase):
    def test_imports_calls_and_urls_with_line_evidence(self) -> None:
        self.write(
            "tests/test_net.py",
            """\
            import requests
            from urllib import request

            def test_x():
                requests.get('http://localhost:8080/health')
            """,
        )
        self.assertEqual(
            self.network_evidence(),
            ("tests/test_net.py:1", "tests/test_net.py:2", "tests/test_net.py:5"),
        )
        finding = self.findings()[NETWORK_ID][0]
        self.assertEqual(finding.severity, "WARN")
        self.assertIn("likely static evidence", finding.message)
        self.assertIn("not observed network activity", finding.message)

    def test_stdlib_clients_detected(self) -> None:
        self.write(
            "test_stdlib.py",
            """\
            import http.client
            import urllib.request

            def test_y():
                urllib.request.urlopen('https://example.com')
            """,
        )
        self.assertEqual(
            self.network_evidence(),
            ("test_stdlib.py:1", "test_stdlib.py:2", "test_stdlib.py:5"),
        )

    def test_comments_and_docstrings_produce_nothing(self) -> None:
        self.write(
            "test_quiet.py",
            """\
            # requests.get('https://example.com')
            \"\"\"Calls https://example.com via requests.\"\"\"

            def test_a():
                assert True
            """,
        )
        self.assertEqual(self.findings(), {})

    def test_non_test_source_is_ignored(self) -> None:
        self.write("src/app.py", "import requests\nrequests.get('https://x.example')\n")
        self.write("tests/helpers.py", "import requests\n")
        self.assertEqual(self.findings(), {})


class TestNetworkJavaScript(ScanTestCase):
    def test_js_network_references(self) -> None:
        self.write(
            "src/api.test.ts",
            """\
            import axios from 'axios';
            const http = require('node:https');
            // fetch('https://ignored.example')
            /* new WebSocket('wss://x') */
            test('x', async () => {
              await fetch('http://127.0.0.1:3000/ping');
              const ws = new WebSocket('ws://a');
            });
            """,
        )
        self.assertEqual(
            self.network_evidence(),
            ("src/api.test.ts:1", "src/api.test.ts:2", "src/api.test.ts:6", "src/api.test.ts:7"),
        )

    def test_dunder_tests_directory_and_spec_files(self) -> None:
        self.write("pkg/__tests__/util.js", "const x = new XMLHttpRequest();\n")
        self.write("pkg/client.spec.js", "const y = 'https://api.example.test';\n")
        self.write("pkg/app.js", "fetch('https://example.com');\n")
        self.assertEqual(
            self.network_evidence(),
            ("pkg/__tests__/util.js:1", "pkg/client.spec.js:1"),
        )

    def test_js_comments_ignored(self) -> None:
        self.write(
            "x.test.js",
            "// axios.get('https://a')\n/*\n fetch('http://b')\n*/\nconst s = 1;\n",
        )
        self.assertEqual(self.findings(), {})


class TestEnvironment(ScanTestCase):
    def test_python_env_reads_and_dedup(self) -> None:
        self.write("README.md", "Set API_TOKEN and DATABASE_URL.\n")
        self.write(
            "test_env.py",
            """\
            import os

            def test_env():
                a = os.environ['SECRET_KEY']
                b = os.environ.get('SECRET_KEY')
                c = os.getenv('OTHER_FLAG')
                d = os.environ['API_TOKEN']
            """,
        )
        self.assertEqual(
            self.undocumented(),
            {
                "OTHER_FLAG": ("test_env.py:6",),
                "SECRET_KEY": ("test_env.py:4", "test_env.py:5"),
            },
        )

    def test_js_env_reads(self) -> None:
        self.write(".env.example", "DB_HOST=\nAPI_URL=\n")
        self.write(
            "src/app.test.ts",
            """\
            const a = process.env.MISSING_ONE;
            const b = process.env['MISSING_TWO'];
            const c = import.meta.env.API_URL;
            const d = import.meta.env.VITE_SECRET;
            """,
        )
        self.assertEqual(
            self.undocumented(),
            {
                "MISSING_ONE": ("src/app.test.ts:1",),
                "MISSING_TWO": ("src/app.test.ts:2",),
                "VITE_SECRET": ("src/app.test.ts:4",),
            },
        )

    def test_dotenv_file_is_never_read(self) -> None:
        self.write(".env", "LEAKED_NAME=super-secret-value\n")
        self.write("test_a.py", "import os\nx = os.environ['LEAKED_NAME']\n")
        findings = self.findings()
        self.assertIn(ENV_UNDOCUMENTED_ID, findings)
        for finding in scan_repository(self.root):
            self.assertNotIn("super-secret-value", finding.message)
            self.assertNotIn("super-secret-value", " ".join(finding.evidence))

    def test_dynamic_access_is_flagged_without_names(self) -> None:
        self.write(
            "test_dyn.py",
            """\
            import os

            def test_d(var):
                a = os.environ[var]
                b = os.getenv(var)
            """,
        )
        self.write("dyn.test.js", "const k = 'x';\nconst v = process.env[k];\n")
        dyn = self.findings()[ENV_DYNAMIC_ID][0]
        self.assertEqual(
            dyn.evidence,
            ("dyn.test.js:2", "test_dyn.py:4", "test_dyn.py:5"),
        )
        self.assertNotIn(ENV_UNDOCUMENTED_ID, self.findings())


class TestFileSelection(ScanTestCase):
    def test_excluded_directories_are_skipped(self) -> None:
        for rel in (
            "node_modules/pkg/a.test.js",
            ".venv/lib/test_b.py",
            "venv/test_c.py",
            "__pycache__/test_d.py",
            "dist/e.test.js",
            "build/test_f.py",
            ".hidden/test_g.py",
            ".git/test_h.py",
        ):
            self.write(rel, "import requests\n")
        self.assertEqual(self.findings(), {})

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_escaping_repository_is_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside, "test_external.py")
            target.write_text("import requests\nimport os\nos.environ['EXT_VAR']\n")
            link = self.root / "tests" / "test_link.py"
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(target, link)
            except OSError:
                self.skipTest("cannot create symlink")
            self.assertEqual(self.findings(), {})

    def test_deterministic_output(self) -> None:
        self.write("README.md", "")
        self.write("test_one.py", "import requests\nimport os\nos.getenv('A_B')\n")
        self.write("z.test.js", "fetch('https://a');\n")
        self.assertEqual(scan_repository(self.root), scan_repository(self.root))


if __name__ == "__main__":
    unittest.main()
