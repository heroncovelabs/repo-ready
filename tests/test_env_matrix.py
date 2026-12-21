import dataclasses
import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.env_matrix import (
    DriftFinding,
    MatrixReport,
    VersionDeclaration,
    check_toolchain_matrix,
)


class EnvMatrixTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        self.root.mkdir()
        self.outside = Path(tmp.name).resolve() / "outside"
        self.outside.mkdir()

    def write(self, rel: str, text: str) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    def report(self) -> MatrixReport:
        return check_toolchain_matrix(self.root)

    def decls(self) -> list[tuple[str, str, int, str, str]]:
        return [
            (d.tool, d.source, d.line, d.value, d.kind)
            for d in self.report().declarations
        ]

    def keys(self) -> list[tuple[str, str, str, tuple[str, ...]]]:
        return [(f.rule_id, f.severity, f.tool, f.sources) for f in self.report().findings]


class TestTypesAndEmpty(EnvMatrixTestCase):
    def test_dataclasses_are_frozen(self) -> None:
        report = MatrixReport((), ())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.findings = ()  # type: ignore[misc]
        decl = VersionDeclaration("python", "a", 1, "3.12", "pin")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            decl.value = "3.11"  # type: ignore[misc]
        finding = DriftFinding("ENV001", "warn", "node", ("a", "b"), "m")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.message = "x"  # type: ignore[misc]

    def test_empty_repository(self) -> None:
        report = self.report()
        self.assertEqual(report, MatrixReport((), ()))
        self.assertFalse(report.has_drift)
        self.assertEqual(report.tools, ())

    def test_missing_root_and_file_root_give_empty_report(self) -> None:
        self.assertEqual(check_toolchain_matrix(self.root / "nope"), MatrixReport((), ()))
        file_root = self.write("file.txt", "x\n")
        self.assertEqual(check_toolchain_matrix(file_root), MatrixReport((), ()))

    def test_empty_files_are_clean(self) -> None:
        for rel in (".python-version", ".nvmrc", "go.mod", "pyproject.toml",
                    "rust-toolchain.toml", ".github/workflows/ci.yml"):
            self.write(rel, "")
        self.write("package.json", "{}")
        self.assertEqual(self.report(), MatrixReport((), ()))


class TestCollection(EnvMatrixTestCase):
    def test_all_sources_are_collected(self) -> None:
        self.write(
            "pyproject.toml",
            """\
            [project]
            name = "x"
            requires-python = ">=3.11"

            [tool.poetry.dependencies]
            python = "^3.11"
            """,
        )
        self.write(".python-version", "# pyenv\n3.12.1\n")
        self.write("package.json", '{\n  "name": "x",\n  "engines": {\n    "node": ">=20"\n  }\n}\n')
        self.write(".nvmrc", "v20.11.0\n")
        self.write("go.mod", "module example.com/x\n\ngo 1.22\n\ntoolchain go1.22.3\n")
        self.write("rust-toolchain.toml", '[toolchain]\nchannel = "1.75.0"\n')
        self.write(
            ".github/workflows/ci.yml",
            """\
            jobs:
              test:
                strategy:
                  matrix:
                    python: ["3.11", "3.12"]
                steps:
                  - uses: actions/setup-python@v5
                    with:
                      python-version: ${{ matrix.python }}
                  - uses: actions/setup-node@v4
                    with:
                      node-version: '20.x'  # LTS
                  - uses: actions/setup-go@v5
                    with:
                      go-version: "1.22"
                  - uses: dtolnay/rust-toolchain@master
                    with:
                      toolchain: 1.75
            """,
        )
        self.assertEqual(
            self.decls(),
            [
                ("go", ".github/workflows/ci.yml", 15, "1.22", "pin"),
                ("go", "go.mod", 3, "1.22", "minimum"),
                ("go", "go.mod", 5, "go1.22.3", "pin"),
                ("node", ".github/workflows/ci.yml", 12, "20.x", "pin"),
                ("node", ".nvmrc", 1, "v20.11.0", "pin"),
                ("node", "package.json", 4, ">=20", "constraint"),
                ("python", ".python-version", 2, "3.12.1", "pin"),
                ("python", "pyproject.toml", 3, ">=3.11", "constraint"),
                ("python", "pyproject.toml", 6, "^3.11", "constraint"),
                ("rust", ".github/workflows/ci.yml", 18, "1.75", "pin"),
                ("rust", "rust-toolchain.toml", 2, "1.75.0", "pin"),
            ],
        )
        report = self.report()
        self.assertEqual(report.findings, ())
        self.assertFalse(report.has_drift)
        self.assertEqual(report.tools, ("go", "node", "python", "rust"))

    def test_workflow_flow_and_block_lists(self) -> None:
        self.write(
            ".github/workflows/matrix.yaml",
            """\
            jobs:
              test:
                strategy:
                  matrix:
                    python-version: ["3.10", '3.11', 3.12]
                    node-version:
                      - 18
                      # comment
                      - "20"
                    os: [ubuntu-latest]
            """,
        )
        self.write(".github/workflows/notes.txt", "python-version: 2.7\n")
        self.assertEqual(
            self.decls(),
            [
                ("node", ".github/workflows/matrix.yaml", 7, "18", "pin"),
                ("node", ".github/workflows/matrix.yaml", 9, "20", "pin"),
                ("python", ".github/workflows/matrix.yaml", 5, "3.10", "pin"),
                ("python", ".github/workflows/matrix.yaml", 5, "3.11", "pin"),
                ("python", ".github/workflows/matrix.yaml", 5, "3.12", "pin"),
            ],
        )


class TestDrift(EnvMatrixTestCase):
    def test_ci_pin_violating_requires_python(self) -> None:
        self.write("pyproject.toml", '[project]\nrequires-python = ">=3.11,<4"\n')
        self.write(".github/workflows/ci.yml", 'python-version: ["3.10", "3.12"]\n')
        report = self.report()
        self.assertEqual(
            self.keys(),
            [("ENV002", "error", "python", (".github/workflows/ci.yml", "pyproject.toml"))],
        )
        self.assertIn("3.10", report.findings[0].message)
        self.assertIn(".github/workflows/ci.yml:1", report.findings[0].message)
        self.assertTrue(report.has_drift)

    def test_pin_mismatch_between_nvmrc_and_ci(self) -> None:
        self.write(".nvmrc", "20\n")
        self.write(".github/workflows/ci.yml", "node-version: 18\n")
        self.assertEqual(
            self.keys(),
            [("ENV001", "warn", "node", (".github/workflows/ci.yml", ".nvmrc"))],
        )

    def test_matrix_overlapping_pin_is_not_drift(self) -> None:
        self.write(".python-version", "3.12\n")
        self.write(".github/workflows/ci.yml", 'python-version: ["3.11", "3.12.4"]\n')
        self.assertEqual(self.keys(), [])

    def test_go_minimum_and_toolchain(self) -> None:
        self.write("go.mod", "module x\n\ngo 1.22.0\ntoolchain go1.21.5\n")
        self.assertEqual(self.keys(), [("ENV002", "error", "go", ("go.mod",))])

    def test_rust_channel_mismatch_and_named_channels(self) -> None:
        self.write("rust-toolchain.toml", '[toolchain]\nchannel = "1.75.0"\n')
        self.write(".github/workflows/a.yml", "toolchain: 1.74\n")
        self.write(".github/workflows/b.yml", "toolchain: stable\n")
        self.assertEqual(
            self.keys(),
            [("ENV001", "warn", "rust", (".github/workflows/a.yml", "rust-toolchain.toml"))],
        )

    def test_npm_range_syntaxes(self) -> None:
        cases = {
            "^18.17.0 || >=20": ("20", "16"),
            "18 - 20": ("20.1.0", "21"),
            "~20.10": ("20.10.3", "20.11"),
            ">= 18 < 21": ("18", "21"),
            "20.x": ("v20.11.0", "22"),
        }
        for constraint, (ok, bad) in cases.items():
            with self.subTest(constraint=constraint):
                self.write("package.json", '{"engines": {"node": "%s"}}' % constraint)
                self.write(".github/workflows/ci.yml", f"node-version: {ok}\n")
                self.assertEqual(self.keys(), [])
                self.write(".github/workflows/ci.yml", f"node-version: {bad}\n")
                self.assertEqual([k[0] for k in self.keys()], ["ENV002"])

    def test_pep440_syntaxes(self) -> None:
        cases = {
            "~=3.11": ("3.13", "3.10"),
            "==3.12.*": ("3.12.4", "3.11"),
            ">3.10,!=3.11.2": ("3.11.3", "3.11.2"),
            "<=3.12": ("3.12.0", "3.12.1"),
        }
        for constraint, (ok, bad) in cases.items():
            with self.subTest(constraint=constraint):
                self.write("pyproject.toml", f'[project]\nrequires-python = "{constraint}"\n')
                self.write(".python-version", f"{ok}\n")
                self.assertEqual(self.keys(), [])
                self.write(".python-version", f"{bad}\n")
                self.assertEqual([k[0] for k in self.keys()], ["ENV002"])

    def test_partial_pin_may_satisfy_constraint(self) -> None:
        self.write("pyproject.toml", '[project]\nrequires-python = ">=3.11.4"\n')
        self.write(".python-version", "3.11\n3\n")
        self.assertEqual(self.keys(), [])

    def test_unparseable_values_are_not_compared(self) -> None:
        self.write("pyproject.toml", '[project]\nrequires-python = "lol what"\n')
        self.write(".python-version", "pypy3.10\n")
        self.write(".nvmrc", "lts/*\n")
        self.write("package.json", '{"engines": {"node": ">=20"}}')
        self.write(".github/workflows/ci.yml", "node-version: '*'\n")
        report = self.report()
        self.assertEqual(report.findings, ())
        self.assertEqual(len(report.declarations), 5)


class TestMalformedAndSafety(EnvMatrixTestCase):
    def test_malformed_files_are_reported(self) -> None:
        self.write("pyproject.toml", "[project\n")
        self.write("package.json", "{not json")
        self.write("rust-toolchain.toml", "channel = = 1\n")
        (self.root / ".nvmrc").write_bytes(b"\xff\xfe20\n")
        self.assertEqual(
            self.keys(),
            [
                ("ENV003", "warn", "node", (".nvmrc",)),
                ("ENV003", "warn", "node", ("package.json",)),
                ("ENV003", "warn", "python", ("pyproject.toml",)),
                ("ENV003", "warn", "rust", ("rust-toolchain.toml",)),
            ],
        )
        self.assertFalse(self.report().has_drift)

    def test_wrong_value_types_are_ignored(self) -> None:
        self.write("pyproject.toml", "project = 3\n[tool]\npoetry = []\n")
        self.write("package.json", '{"engines": ["node"]}')
        self.write("rust-toolchain.toml", "[toolchain]\nchannel = 175\n")
        self.write(".github/workflows/ci.yml", "jobs: [\n  python-version:\n")
        self.assertEqual(self.report(), MatrixReport((), ()))
        self.write("package.json", "[1, 2]")
        self.assertEqual(self.report(), MatrixReport((), ()))

    def test_directory_in_place_of_file(self) -> None:
        (self.root / ".python-version").mkdir()
        self.assertEqual(self.keys(), [("ENV003", "warn", "python", (".python-version",))])

    def test_symlinks(self) -> None:
        (self.outside / ".nvmrc").write_text("18\n", encoding="utf-8")
        os.symlink(self.outside / ".nvmrc", self.root / ".nvmrc")
        self.write("versions/py", "3.12\n")
        os.symlink("versions/py", self.root / ".python-version")
        report = self.report()
        self.assertEqual(self.keys(), [("ENV003", "warn", "node", (".nvmrc",))])
        self.assertNotIn("18", report.findings[0].message)
        self.assertEqual(
            [(d.source, d.value) for d in report.declarations],
            [(".python-version", "3.12")],
        )

    def test_oversized_file_is_skipped(self) -> None:
        self.write(".python-version", "3.12\n" + "#" * 1_100_000)
        self.assertEqual(self.keys(), [("ENV003", "warn", "python", (".python-version",))])

    def test_secret_like_values_never_reach_report(self) -> None:
        token = "ghp" + "_" + "Ab1" * 20
        self.write(
            ".github/workflows/ci.yml",
            f"""\
            python-version: ${{{{ secrets.PY }}}}
            node-version: {token}
            go-version: "1.22" # {token}
            """,
        )
        self.write(".nvmrc", "AKIA" + "ABCD" * 4 + "$%{}\n")
        report = self.report()
        self.assertNotIn(token, repr(report))
        self.assertNotIn("secrets", repr(report))
        self.assertNotIn("AKIA", repr(report))
        self.assertEqual(
            [(d.tool, d.value) for d in report.declarations], [("go", "1.22")]
        )


class TestDeterminism(EnvMatrixTestCase):
    def test_repeated_runs_are_identical_and_sorted(self) -> None:
        self.write("pyproject.toml", '[project]\nrequires-python = ">=3.12"\n')
        self.write(".python-version", "3.11\n")
        for name in ("z.yml", "a.yml", "m.yaml"):
            self.write(f".github/workflows/{name}", 'python-version: ["3.10", "3.13"]\n')
        self.write(".nvmrc", "18\n")
        self.write(".github/workflows/a.yml", "node-version: 20\npython-version: 3.9\n")
        first = self.report()
        self.assertEqual(first, self.report())
        self.assertEqual(
            list(first.findings),
            sorted(first.findings, key=lambda f: (f.tool, f.rule_id, f.sources, f.message)),
        )
        self.assertEqual(
            list(first.declarations),
            sorted(
                first.declarations,
                key=lambda d: (d.tool, d.source, d.line, d.value, d.kind),
            ),
        )
        self.assertEqual(len(set(first.findings)), len(first.findings))
        self.assertTrue(first.has_drift)


if __name__ == "__main__":
    unittest.main()
