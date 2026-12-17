import dataclasses
import os
import textwrap
from pathlib import Path

import pytest

from repo_ready.env_schema import (
    EnvParityReport,
    check_env_parity,
    find_env_lookups,
    parse_env_template,
)


def write(root: Path, relpath: str, text: str) -> Path:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def test_empty_repository_is_in_parity(tmp_path):
    report = check_env_parity(tmp_path)
    assert report == EnvParityReport((), (), (), (), ())
    assert report.ok


def test_report_is_frozen(tmp_path):
    report = check_env_parity(tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.documented = ("X",)  # type: ignore[misc]


def test_undocumented_required_and_unused_template_keys(tmp_path):
    write(
        tmp_path,
        ".env.example",
        """\
        # Database settings
        DATABASE_URL=postgres://localhost/db
        export API_TOKEN="changeme"
        UNUSED_KEY=
        """,
    )
    write(
        tmp_path,
        "src/app/settings.py",
        """\
        import os

        DB = os.environ["DATABASE_URL"]
        TOKEN = os.getenv("API_TOKEN")
        SECRET = os.environ.get("SECRET_KEY")
        DEBUG = os.getenv("DEBUG", "0")
        """,
    )
    report = check_env_parity(tmp_path)
    assert report.documented == ("API_TOKEN", "DATABASE_URL", "UNUSED_KEY")
    assert report.required == ("API_TOKEN", "DATABASE_URL", "SECRET_KEY")
    assert report.optional == ("DEBUG",)
    assert report.undocumented_required == ("SECRET_KEY",)
    assert report.unused_template_keys == ("UNUSED_KEY",)
    assert not report.ok


def test_optional_lookups_count_as_used_but_not_required(tmp_path):
    write(tmp_path, ".env.example", "LOG_LEVEL=info\n")
    write(
        tmp_path,
        "app.py",
        """\
        import os
        LEVEL = os.environ.get("LOG_LEVEL", "info")
        PORT = os.getenv("PORT", default="8000")
        """,
    )
    report = check_env_parity(tmp_path)
    assert report.optional == ("LOG_LEVEL", "PORT")
    assert report.undocumented_required == ()
    assert report.unused_template_keys == ()
    assert report.ok


def test_none_default_is_required_and_mixed_use_is_required():
    required, optional = find_env_lookups(
        textwrap.dedent(
            """\
            import os
            a = os.getenv("A", None)
            b = os.getenv(key="B", default=None)
            c = os.getenv("C", "x")
            c2 = os.environ["C"]
            """
        )
    )
    assert required == {"A", "B", "C"}
    assert optional == {"C"}


def test_mixed_use_is_reported_only_as_required(tmp_path):
    write(tmp_path, "a.py", "import os\nx = os.getenv('X', '1')\n")
    write(tmp_path, "b.py", "import os\ny = os.environ['X']\n")
    report = check_env_parity(tmp_path)
    assert report.required == ("X",)
    assert report.optional == ()


def test_import_aliases_are_resolved():
    required, optional = find_env_lookups(
        textwrap.dedent(
            """\
            import os as operating_system
            from os import environ, getenv as ge
            from os import environ as env

            operating_system.environ["A"]
            operating_system.getenv("B")
            environ["C"]
            env.get("D", "fallback")
            ge("E")
            """
        )
    )
    assert required == {"A", "B", "C", "E"}
    assert optional == {"D"}


def test_non_os_and_dynamic_lookups_are_ignored():
    required, optional = find_env_lookups(
        textwrap.dedent(
            """\
            import os
            import config

            name = "DYNAMIC"
            os.environ[name]
            os.getenv(name)
            os.environ.get(f"PREFIX_{name}")
            os.environ[""]
            config.environ["NOT_OS"]
            config.getenv("NOT_OS")
            getenv("NOT_IMPORTED")
            environ["NOT_IMPORTED"]
            {}.get("NOT_ENV")
            """
        )
    )
    assert required == set()
    assert optional == set()


def test_unparsable_python_is_skipped(tmp_path):
    write(tmp_path, "broken.py", "def oops(:\n    os.environ['BROKEN']\n")
    (tmp_path / "nul.py").write_bytes(b"import os\x00\n")
    (tmp_path / "binary.py").write_bytes(b"\xff\xfe\x00garbage")
    write(tmp_path, "ok.py", "import os\nos.environ['GOOD']\n")
    assert check_env_parity(tmp_path).required == ("GOOD",)
    assert find_env_lookups("def (") == (set(), set())


def test_template_parsing_ignores_malformed_lines():
    text = (
        "\N{ZERO WIDTH NO-BREAK SPACE}FIRST=1\n"
        "\n"
        "# COMMENTED=1\n"
        "   INDENTED = spaced\n"
        "export  EXPORTED=1\n"
        "1BAD=1\n"
        "BAD-DASH=1\n"
        "no_equals_sign\n"
        "=novalue\n"
        "lower_case=ok\r\n"
    )
    assert parse_env_template(text) == {"FIRST", "INDENTED", "EXPORTED", "lower_case"}
    assert parse_env_template("") == set()


def test_template_values_are_never_reported(tmp_path):
    secret = "s3cr3t-value-should-not-leak"
    write(tmp_path, ".env.example", f"API_KEY={secret}\nOTHER={secret}\n")
    write(tmp_path, "app.py", "import os\nos.environ['API_KEY']\n")
    report = check_env_parity(tmp_path)
    assert secret not in repr(report)
    assert report.unused_template_keys == ("OTHER",)


def test_real_env_files_are_not_read(tmp_path):
    write(tmp_path, ".env", "REAL_ONLY=topsecret\n")
    write(tmp_path, ".env.local", "LOCAL_ONLY=topsecret\n")
    write(tmp_path, "app.py", "import os\nos.environ['REAL_ONLY']\n")
    report = check_env_parity(tmp_path)
    assert report.documented == ()
    assert report.undocumented_required == ("REAL_ONLY",)
    assert "topsecret" not in repr(report)


def test_skipped_directories_and_non_python_files(tmp_path):
    for rel in (".git/hook.py", ".venv/lib/x.py", "venv/x.py", "node_modules/pkg/x.py"):
        write(tmp_path, rel, "import os\nos.environ['VENDORED']\n")
    write(tmp_path, "script.sh", "echo $SHELL_ONLY\n")
    write(tmp_path, "notes.txt", "os.environ['TEXT_ONLY']\n")
    assert check_env_parity(tmp_path) == EnvParityReport((), (), (), (), ())


def test_symlinks_are_not_followed(tmp_path):
    root = tmp_path / "repo"
    outside = tmp_path / "outside"
    root.mkdir()
    write(outside, "env.example", "OUTSIDE_KEY=1\n")
    write(outside, "pkg/mod.py", "import os\nos.environ['OUTSIDE_VAR']\n")
    os.symlink(outside / "env.example", root / ".env.example")
    os.symlink(outside / "pkg", root / "pkg")
    os.symlink(outside / "pkg" / "mod.py", root / "link.py")
    assert check_env_parity(root) == EnvParityReport((), (), (), (), ())


def test_directory_named_template_is_ignored(tmp_path):
    (tmp_path / ".env.example").mkdir()
    assert check_env_parity(tmp_path).documented == ()


def test_output_is_deterministic_and_sorted(tmp_path):
    write(tmp_path, ".env.example", "ZETA=1\nALPHA=1\nZETA=2\n")
    write(tmp_path, "b.py", "import os\nos.environ['MIKE']\nos.environ['BRAVO']\n")
    write(tmp_path, "a/c.py", "import os\nos.getenv('MIKE')\nos.getenv('ALPHA')\n")
    first = check_env_parity(tmp_path)
    assert first == check_env_parity(tmp_path)
    assert first.documented == ("ALPHA", "ZETA")
    assert first.required == ("ALPHA", "BRAVO", "MIKE")
    assert first.undocumented_required == ("BRAVO", "MIKE")
    assert first.unused_template_keys == ("ZETA",)
    for field in dataclasses.fields(first):
        value = getattr(first, field.name)
        assert isinstance(value, tuple)
        assert list(value) == sorted(set(value))


def test_accepts_string_root(tmp_path):
    write(tmp_path, ".env.example", "A=1\n")
    assert check_env_parity(str(tmp_path)).documented == ("A",)  # type: ignore[arg-type]


def test_missing_or_file_root_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        check_env_parity(tmp_path / "missing")
    file_root = write(tmp_path, "file.txt", "x\n")
    with pytest.raises(NotADirectoryError):
        check_env_parity(file_root)
