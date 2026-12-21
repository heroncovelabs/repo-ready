import json
import tomllib
from pathlib import Path

import pytest

from repo_ready.demo_fixtures import (
    DEFAULT_PROFILE,
    PROFILES,
    create_demo_repo,
    demo_files,
)


def _read(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8")


def test_default_profile_is_needs_work() -> None:
    assert DEFAULT_PROFILE == "needs_work"
    assert PROFILES == ("needs_work", "exemplar")


def test_create_demo_repo_writes_files(tmp_path: Path) -> None:
    result = create_demo_repo(tmp_path / "demo")
    root = tmp_path / "demo"
    assert result["profile"] == "needs_work"
    assert result["root"] == str(root.resolve())
    assert result["files"] == sorted(result["files"])
    for rel in result["files"]:
        assert (root / rel).is_file(), rel
    assert "pyproject.toml" in result["files"]
    assert "src/demo_app/greeting.py" in result["files"]
    assert "tests/test_fetch.py" in result["files"]
    assert "src/demo_app" in result["directories"]
    assert "tests" in result["directories"]


def test_result_is_json_serializable(tmp_path: Path) -> None:
    result = create_demo_repo(tmp_path)
    payload = json.dumps(result, sort_keys=True)
    assert json.loads(payload)["profile"] == "needs_work"
    assert result["commands"][0].startswith("cd ")
    assert "repo-ready check ." in result["commands"]


def test_needs_work_profile_has_expected_gaps(tmp_path: Path) -> None:
    result = create_demo_repo(tmp_path, profile="needs_work")
    files = set(result["files"])
    assert "requirements.lock" not in files
    assert ".gitignore" not in files
    assert "LICENSE" not in files
    assert "CONTRIBUTING.md" not in files
    assert "tests/test_fetch.py" in files
    assert "dependency.lock_missing" in result["expectations"]["findings"]
    assert "test.network_reference" in result["expectations"]["findings"]
    assert "test.env_undocumented" in result["expectations"]["findings"]
    assert result["expectations"]["status"] == "WARN"


def test_exemplar_profile_closes_the_gaps(tmp_path: Path) -> None:
    result = create_demo_repo(tmp_path, profile="exemplar")
    files = set(result["files"])
    assert {
        "requirements.lock",
        ".gitignore",
        "LICENSE",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        ".env.example",
        ".github/workflows/ci.yml",
        "tests/test_hermetic.py",
    } <= files
    assert "tests/test_fetch.py" not in files
    assert result["expectations"]["status"] == "PASS"
    assert result["expectations"]["findings"] == []


def test_exemplar_workflow_is_pinned_and_scoped(tmp_path: Path) -> None:
    create_demo_repo(tmp_path, profile="exemplar")
    workflow = _read(tmp_path, ".github/workflows/ci.yml")
    assert "permissions:" in workflow
    assert "timeout-minutes:" in workflow
    assert "actions/checkout@v4" not in workflow
    assert "actions/setup-python@v5" not in workflow
    assert "persist-credentials: false" in workflow


def test_needs_work_workflow_uses_floating_tags(tmp_path: Path) -> None:
    create_demo_repo(tmp_path, profile="needs_work")
    workflow = _read(tmp_path, ".github/workflows/ci.yml")
    assert "actions/checkout@v4" in workflow
    assert "permissions:" not in workflow


def test_pyproject_is_valid_and_declares_metadata(tmp_path: Path) -> None:
    create_demo_repo(tmp_path, profile="exemplar")
    data = tomllib.loads(_read(tmp_path, "pyproject.toml"))
    project = data["project"]
    assert project["name"] == "demo-app"
    assert project["version"] == "0.1.0"
    assert project["requires-python"] == ">=3.11,<4"
    assert project["license"] == {"text": "MIT"}
    assert data["build-system"]["requires"]


def test_generated_python_files_compile(tmp_path: Path) -> None:
    create_demo_repo(tmp_path, profile="exemplar")
    for rel in ("src/demo_app/__init__.py", "src/demo_app/greeting.py", "tests/test_hermetic.py"):
        compile(_read(tmp_path, rel), rel, "exec")


def test_generated_tests_are_hermetic_in_exemplar(tmp_path: Path) -> None:
    create_demo_repo(tmp_path, profile="exemplar")
    for rel in ("tests/test_greeting.py", "tests/test_hermetic.py"):
        text = _read(tmp_path, rel)
        assert "urllib" not in text
        assert "http://" not in text
        assert "https://" not in text
        assert "os.environ" not in text


def test_needs_work_test_references_network_and_env(tmp_path: Path) -> None:
    create_demo_repo(tmp_path, profile="needs_work")
    text = _read(tmp_path, "tests/test_fetch.py")
    assert "urllib.request" in text
    assert "DEMO_API_URL" in text


def test_exemplar_documents_env_variable(tmp_path: Path) -> None:
    create_demo_repo(tmp_path, profile="exemplar")
    assert "DEMO_API_URL=" in _read(tmp_path, ".env.example")


def test_gitignore_covers_required_patterns(tmp_path: Path) -> None:
    create_demo_repo(tmp_path, profile="exemplar")
    rules = {
        line.strip()
        for line in _read(tmp_path, ".gitignore").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert {".env", "__pycache__/", "dist/", ".DS_Store", "*.pem"} <= rules


def test_license_is_recognized_mit(tmp_path: Path) -> None:
    create_demo_repo(tmp_path, profile="exemplar")
    text = _read(tmp_path, "LICENSE")
    assert text.startswith("MIT License")
    assert "Permission is hereby granted" in text
    assert "[year]" not in text


def test_requirements_lock_is_exactly_pinned(tmp_path: Path) -> None:
    create_demo_repo(tmp_path, profile="exemplar")
    lines = [
        line.strip()
        for line in _read(tmp_path, "requirements.lock").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines
    assert all("==" in line for line in lines)


def test_files_are_deterministic(tmp_path: Path) -> None:
    first = create_demo_repo(tmp_path / "a", profile="exemplar")
    second = create_demo_repo(tmp_path / "b", profile="exemplar")
    assert first["files"] == second["files"]
    assert first["directories"] == second["directories"]
    for rel in first["files"]:
        assert _read(tmp_path / "a", rel) == _read(tmp_path / "b", rel)


def test_repeated_calls_are_idempotent(tmp_path: Path) -> None:
    first = create_demo_repo(tmp_path)
    second = create_demo_repo(tmp_path)
    assert first["files"] == second["files"]
    assert first["root"] == second["root"]


def test_existing_directory_is_reused(tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_text("keep me\n", encoding="utf-8")
    result = create_demo_repo(tmp_path)
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "keep me\n"
    assert "keep.txt" not in result["files"]


def test_nested_target_dir_is_created(tmp_path: Path) -> None:
    target = tmp_path / "deep" / "nested" / "demo"
    result = create_demo_repo(target)
    assert target.is_dir()
    assert result["root"] == str(target.resolve())


def test_unknown_profile_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown profile"):
        create_demo_repo(tmp_path, profile="nope")
    assert not (tmp_path / "pyproject.toml").exists()


def test_demo_files_does_not_touch_disk(tmp_path: Path) -> None:
    files = demo_files("exemplar")
    assert "pyproject.toml" in files
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError):
        demo_files("bogus")


def test_demo_files_matches_written_content(tmp_path: Path) -> None:
    files = demo_files("needs_work")
    create_demo_repo(tmp_path, profile="needs_work")
    for rel, text in files.items():
        assert _read(tmp_path, rel) == text


def test_target_dir_is_a_file_raises(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("x\n", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        create_demo_repo(target)


def test_written_files_end_with_newline(tmp_path: Path) -> None:
    result = create_demo_repo(tmp_path, profile="exemplar")
    for rel in result["files"]:
        assert _read(tmp_path, rel).endswith("\n"), rel


def test_commands_quote_paths_with_spaces(tmp_path: Path) -> None:
    target = tmp_path / "demo repo"
    result = create_demo_repo(target)
    assert result["commands"][0] == f"cd '{target.resolve()}'"
