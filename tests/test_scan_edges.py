import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from repo_ready.scan import ENV_DYNAMIC_ID, ENV_UNDOCUMENTED_ID, NETWORK_ID, scan_repository


class EdgeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def write(self, rel: str, text: str) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    def symlink(self, target: Path, rel: str) -> None:
        link = self.root / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError):
            self.skipTest("cannot create symlink")

    def findings(self) -> dict[str, list]:
        result: dict[str, list] = {}
        for finding in scan_repository(self.root):
            result.setdefault(finding.id, []).append(finding)
        return result

    def network_evidence(self) -> tuple[str, ...]:
        found = self.findings().get(NETWORK_ID, [])
        return found[0].evidence if found else ()

    def dynamic_evidence(self) -> tuple[str, ...]:
        found = self.findings().get(ENV_DYNAMIC_ID, [])
        return found[0].evidence if found else ()

    def undocumented(self) -> dict[str, tuple[str, ...]]:
        return {
            finding.message.split()[2]: finding.evidence
            for finding in self.findings().get(ENV_UNDOCUMENTED_ID, [])
        }


class TestPythonNetworkEdges(EdgeTestCase):
    def test_import_variants(self) -> None:
        self.write(
            "test_imports.py",
            """\
            import os, socket
            import httpx as client
            from aiohttp import ClientSession
            from http import client as hc
            from urllib.request import urlopen
            import urllib.parse
            from urllib import parse
            from . import requests
            from .requests import get
            import requests_mock
            """,
        )
        self.assertEqual(
            self.network_evidence(),
            (
                "test_imports.py:1",
                "test_imports.py:2",
                "test_imports.py:3",
                "test_imports.py:4",
                "test_imports.py:5",
            ),
        )

    def test_calls_without_imports_and_non_network_lookalikes(self) -> None:
        self.write(
            "tests/test_calls.py",
            """\
            def test_calls(session):
                socket.create_connection(('db', 5432))
                requests.Session().get('/x')
                session.requests.get('/y')
                my_requests.get('/z')
                urllib.parse.quote('a b')
            """,
        )
        self.assertEqual(
            self.network_evidence(),
            ("tests/test_calls.py:2", "tests/test_calls.py:3"),
        )

    def test_url_strings_outside_docstrings(self) -> None:
        self.write(
            "test_urls.py",
            """\
            def test_u():
                \"\"\"Docstring mentions https://docs.example.\"\"\"
                base = "HTTPS://Upper.example"
                local = f"http://localhost:{8000}"
                other = "ftp://files.example"
                plain = "https only"
            """,
        )
        self.assertEqual(self.network_evidence(), ("test_urls.py:3", "test_urls.py:4"))

    def test_syntax_error_and_null_bytes_are_skipped(self) -> None:
        self.write("test_broken.py", "import requests\ndef (:\n")
        (self.root / "test_null.py").write_bytes(b"import requests\x00\n")
        self.assertEqual(self.findings(), {})

    def test_suffix_named_python_tests(self) -> None:
        self.write("pkg/client_test.py", "import requests\n")
        self.write("pkg/testing.py", "import requests\n")
        self.write("pkg/conftest.py", "import requests\n")
        self.assertEqual(self.network_evidence(), ("pkg/client_test.py:1",))


class TestJavaScriptEdges(EdgeTestCase):
    def test_module_imports_for_net_and_tls(self) -> None:
        self.write(
            "net.test.mjs",
            """\
            import net from "node:net";
            import * as tls from 'tls';
            const dgram = require( 'dgram' );
            const lazy = await import('node-fetch');
            import path from 'node:path';
            import { netlify } from 'netlify';
            """,
        )
        self.assertEqual(
            self.network_evidence(),
            ("net.test.mjs:1", "net.test.mjs:2", "net.test.mjs:3", "net.test.mjs:4"),
        )

    def test_calls_and_lookalikes(self) -> None:
        self.write(
            "calls.spec.tsx",
            """\
            net.connect(80, 'db');
            tls.connect({ port: 443 });
            axios.create();
            prefetch('/x');
            $fetch('/y');
            client.net.connect(1);
            got ('/z');
            """,
        )
        self.assertEqual(
            self.network_evidence(),
            ("calls.spec.tsx:1", "calls.spec.tsx:2", "calls.spec.tsx:3", "calls.spec.tsx:7"),
        )

    def test_comment_markers_inside_strings_are_kept(self) -> None:
        self.write(
            "strings.test.js",
            """\
            const url = 'https://keep.example'; // fetch('https://drop.example')
            const pat = "/* not a comment */";
            const tpl = `multi
            http://inside.template`;
            /* fetch('https://a')
               axios.get('https://b') */ const after = 1;
            const esc = 'it\\'s // fine'; fetch('/x');
            """,
        )
        self.assertEqual(
            self.network_evidence(),
            ("strings.test.js:1", "strings.test.js:4", "strings.test.js:7"),
        )

    def test_unterminated_comment_and_string(self) -> None:
        self.write("open.test.js", "const s = 'fetch(\nfetch('/x');\n/* axios.get('/y')\n")
        self.assertEqual(self.network_evidence(), ("open.test.js:1", "open.test.js:2"))

    def test_typescript_suffixes_and_non_test_js(self) -> None:
        for rel in ("a.test.cts", "b.spec.mts", "c.test.jsx", "d.spec.cjs"):
            self.write(rel, "fetch('/x');\n")
        self.write("e.test.json", "fetch('/x');\n")
        self.write("helper.ts", "fetch('/x');\n")
        self.assertEqual(
            self.network_evidence(),
            ("a.test.cts:1", "b.spec.mts:1", "c.test.jsx:1", "d.spec.cjs:1"),
        )


class TestEnvironmentEdges(EdgeTestCase):
    def test_readme_variants_and_env_example_formats(self) -> None:
        self.write("README", "Uses FROM_PLAIN_README.\n")
        self.write("README.rst", "``FROM_RST``\n")
        self.write(
            ".env.example",
            """\
            # COMMENTED_OUT=1
            export EXPORTED_VAR=x
              SPACED_VAR = y
            not an assignment
            """,
        )
        self.write(
            "test_doc.py",
            """\
            import os
            os.getenv('FROM_PLAIN_README')
            os.getenv('FROM_RST')
            os.getenv('EXPORTED_VAR')
            os.getenv('SPACED_VAR')
            os.getenv('COMMENTED_OUT')
            """,
        )
        self.assertEqual(self.undocumented(), {"COMMENTED_OUT": ("test_doc.py:6",)})

    def test_nested_readme_and_other_example_files_do_not_document(self) -> None:
        self.write("docs/README.md", "NESTED_VAR\n")
        self.write("config/.env.example", "CONFIG_VAR=\n")
        self.write(".env.sample", "SAMPLE_VAR=\n")
        self.write(
            "x.test.js",
            "process.env.NESTED_VAR;\nprocess.env.CONFIG_VAR;\nprocess.env.SAMPLE_VAR;\n",
        )
        self.assertEqual(
            self.undocumented(),
            {
                "CONFIG_VAR": ("x.test.js:2",),
                "NESTED_VAR": ("x.test.js:1",),
                "SAMPLE_VAR": ("x.test.js:3",),
            },
        )

    def test_dotenv_never_documents_or_leaks(self) -> None:
        self.write(".env", "ONLY_IN_DOTENV=hunter2-secret\n")
        self.write(".env.local", "ONLY_IN_DOTENV=hunter2-secret\n")
        self.write("test_secret.py", "import os\nos.environ['ONLY_IN_DOTENV']\n")
        self.assertEqual(self.undocumented(), {"ONLY_IN_DOTENV": ("test_secret.py:2",)})
        for finding in scan_repository(self.root):
            self.assertNotIn("hunter2-secret", finding.message)
            self.assertNotIn("hunter2-secret", " ".join(finding.evidence))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_documentation_symlinked_to_dotenv_is_not_read(self) -> None:
        dotenv = self.write(".env", "LINKED_SECRET=hunter2-secret\n")
        self.symlink(dotenv, "README.md")
        self.symlink(dotenv, ".env.example")
        self.write("test_link.py", "import os\nos.getenv('LINKED_SECRET')\n")
        self.assertEqual(self.undocumented(), {"LINKED_SECRET": ("test_link.py:2",)})

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_documentation_symlink_outside_root_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside, "README.md")
            target.write_text("EXTERNAL_DOC\n", encoding="utf-8")
            self.symlink(target, "README.md")
            self.write("test_ext.py", "import os\nos.getenv('EXTERNAL_DOC')\n")
            self.assertEqual(self.undocumented(), {"EXTERNAL_DOC": ("test_ext.py:2",)})

    def test_python_dynamic_indexing(self) -> None:
        self.write(
            "test_dyn.py",
            """\
            import os
            PREFIX = 'APP_'
            a = os.environ[PREFIX + 'X']
            b = os.environ.get(f'{PREFIX}Y')
            c = os.getenv(name)
            d = os.environ.get()
            os.environ['WRITTEN'] = '1'
            del os.environ['DELETED']
            e = os.environ.get('LITERAL', 'default')
            """,
        )
        self.assertEqual(
            self.dynamic_evidence(), ("test_dyn.py:3", "test_dyn.py:4", "test_dyn.py:5")
        )
        self.assertEqual(self.undocumented(), {"LITERAL": ("test_dyn.py:9",)})

    def test_js_dynamic_indexing(self) -> None:
        self.write(
            "dyn.test.ts",
            """\
            const a = process.env[key];
            const b = import.meta.env[ `VITE_${mode}` ];
            const c = process.env[`TEMPLATE_NAME`];
            const d = process.env[ "SPACED" ];
            const e = myprocess.env.NOT_ENV;
            // process.env[commented]
            """,
        )
        self.assertEqual(self.dynamic_evidence(), ("dyn.test.ts:1", "dyn.test.ts:2"))
        self.assertEqual(
            self.undocumented(),
            {"SPACED": ("dyn.test.ts:4",), "TEMPLATE_NAME": ("dyn.test.ts:3",)},
        )

    def test_dynamic_names_are_never_reported_as_undocumented(self) -> None:
        self.write("test_d.py", "import os\nos.environ[name]\n")
        finding = self.findings()[ENV_DYNAMIC_ID][0]
        self.assertNotIn("name", finding.message.split())
        self.assertNotIn(ENV_UNDOCUMENTED_ID, self.findings())


class TestFileSelectionEdges(EdgeTestCase):
    def test_excluded_directories_at_any_depth(self) -> None:
        for rel in (
            "pkg/node_modules/a.test.js",
            "pkg/sub/dist/test_b.py",
            "pkg/build/__tests__/c.js",
            "pkg/.cache/test_d.py",
        ):
            self.write(rel, "import requests\nfetch('/x');\n")
        self.write("pkg/distribution/test_kept.py", "import requests\n")
        self.assertEqual(self.network_evidence(), ("pkg/distribution/test_kept.py:1",))

    def test_test_named_directories_are_not_files(self) -> None:
        (self.root / "test_dir.py").mkdir()
        (self.root / "dir.test.js").mkdir()
        self.assertEqual(self.findings(), {})

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_inside_repository_is_scanned(self) -> None:
        target = self.write("shared/net_cases.py", "import requests\n")
        self.symlink(target, "tests/test_linked.py")
        self.assertEqual(self.network_evidence(), ("tests/test_linked.py:1",))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_dangling_symlink_is_skipped(self) -> None:
        self.symlink(self.root / "missing.py", "test_dangling.py")
        self.assertEqual(self.findings(), {})

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_directory_symlink_escaping_repository_is_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as outside:
            Path(outside, "test_ext.py").write_text("import requests\n", encoding="utf-8")
            self.symlink(Path(outside), "linked_dir")
            self.assertEqual(self.findings(), {})

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_relative_symlink_escaping_repository_is_excluded(self) -> None:
        with tempfile.TemporaryDirectory(dir=self.root.parent) as outside:
            Path(outside, "test_ext.py").write_text("import requests\n", encoding="utf-8")
            rel_target = Path("..", Path(outside).name, "test_ext.py")
            self.symlink(rel_target, "test_rel.py")
            self.assertEqual(self.findings(), {})

    @unittest.skipIf(
        not hasattr(os, "geteuid") or os.geteuid() == 0, "permission bits not enforced"
    )
    def test_permission_denied_test_file_is_skipped(self) -> None:
        locked = self.write("test_locked.py", "import requests\n")
        self.write("test_open.py", "import requests\n")
        locked.chmod(0)
        self.addCleanup(locked.chmod, 0o600)
        self.assertEqual(self.network_evidence(), ("test_open.py:1",))

    def test_read_errors_do_not_abort_scan(self) -> None:
        self.write("README.md", "DOC_VAR\n")
        self.write("test_bad.py", "import requests\n")
        self.write("bad.test.js", "fetch('/x');\n")
        self.write("test_good.py", "import os\nos.getenv('DOC_VAR')\nimport socket\n")
        real_read_text = Path.read_text

        def flaky_read_text(path: Path, *args, **kwargs) -> str:
            if path.name in {"README.md", "test_bad.py", "bad.test.js"}:
                raise PermissionError(13, "Permission denied", str(path))
            return real_read_text(path, *args, **kwargs)

        with mock.patch.object(Path, "read_text", flaky_read_text):
            findings = self.findings()
        self.assertEqual(findings[NETWORK_ID][0].evidence, ("test_good.py:3",))
        self.assertEqual(findings[ENV_UNDOCUMENTED_ID][0].evidence, ("test_good.py:2",))

    def test_invalid_utf8_is_tolerated(self) -> None:
        (self.root / "test_bin.py").write_bytes(b"x = '\xff'\nimport requests\n")
        self.assertEqual(self.network_evidence(), ("test_bin.py:2",))

    def test_evidence_is_repo_relative_and_deterministic(self) -> None:
        self.write("b/test_two.py", "import requests\n")
        self.write("a/one.test.js", "fetch('/x');\n")
        first = scan_repository(self.root)
        self.assertEqual(first, scan_repository(self.root))
        self.assertEqual(first, scan_repository(str(self.root)))
        for finding in first:
            for item in finding.evidence:
                self.assertFalse(item.startswith("/"))
                self.assertNotIn(str(self.root), item)


if __name__ == "__main__":
    unittest.main()
