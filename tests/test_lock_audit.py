import json
import os
from pathlib import Path

import pytest

from repo_ready.lock_audit import FAIL, PASS, WARN, audit_lockfiles

HASH = "--hash=sha256:" + "a" * 64


def write(root: Path, relpath: str, text: str) -> Path:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def only_finding(result: dict) -> dict:
    assert len(result["findings"]) == 1
    return result["findings"][0]


# empty repository


def test_empty_directory_passes(tmp_path: Path) -> None:
    result = audit_lockfiles(tmp_path)
    assert result == {
        "root": str(tmp_path),
        "status": PASS,
        "findings": [],
        "summary": {"pass": 0, "warn": 0, "fail": 0},
    }


# Python: pyproject.toml + requirements.lock


def test_python_hash_pinned_lock_passes(tmp_path: Path) -> None:
    write(tmp_path, "pyproject.toml", "[project]\nname = 'app'\n")
    write(tmp_path, "requirements.lock", f"app==1.0 {HASH}\n")
    result = audit_lockfiles(tmp_path)
    assert result["status"] == PASS
    assert result["findings"] == [
        {
            "ecosystem": "python",
            "status": PASS,
            "path": "requirements.lock",
            "message": "requirements.lock is hash-pinned with --hash=sha256:",
        }
    ]


def test_python_hash_prefix_is_enough(tmp_path: Path) -> None:
    write(tmp_path, "pyproject.toml", "")
    write(tmp_path, "requirements.lock", "app==1.0 --hash=sha256:abc\n")
    assert audit_lockfiles(tmp_path)["status"] == PASS


def test_python_missing_lock_fails(tmp_path: Path) -> None:
    write(tmp_path, "pyproject.toml", "")
    result = audit_lockfiles(tmp_path)
    assert result["status"] == FAIL
    finding = only_finding(result)
    assert finding["ecosystem"] == "python"
    assert finding["status"] == FAIL
    assert finding["path"] == "requirements.lock"


def test_pyproject_alone_without_lock_fails(tmp_path: Path) -> None:
    write(tmp_path, "pyproject.toml", "[project]\nname = 'app'\n")
    result = audit_lockfiles(tmp_path)
    assert result["status"] == FAIL
    assert only_finding(result)["path"] == "requirements.lock"


def test_python_lock_directory_is_treated_as_missing(tmp_path: Path) -> None:
    write(tmp_path, "pyproject.toml", "")
    (tmp_path / "requirements.lock").mkdir()
    result = audit_lockfiles(tmp_path)
    assert result["status"] == FAIL
    assert only_finding(result)["path"] == "requirements.lock"


@pytest.mark.parametrize(
    "text",
    [
        "app==1.0\n",
        "app==1.0 --hash=sha512:" + "b" * 128 + "\n",
    ],
)
def test_python_lock_without_sha256_hash_warns(tmp_path: Path, text: str) -> None:
    write(tmp_path, "pyproject.toml", "")
    write(tmp_path, "requirements.lock", text)
    result = audit_lockfiles(tmp_path)
    assert result["status"] == WARN
    finding = only_finding(result)
    assert finding["status"] == WARN
    assert finding["path"] == "requirements.lock"


def test_python_empty_lock_warns(tmp_path: Path) -> None:
    write(tmp_path, "pyproject.toml", "")
    write(tmp_path, "requirements.lock", "")
    result = audit_lockfiles(tmp_path)
    assert result["status"] == WARN
    assert only_finding(result)["status"] == WARN


def test_requirements_lock_without_pyproject_has_no_finding(tmp_path: Path) -> None:
    write(tmp_path, "requirements.lock", "app==1.0\n")
    result = audit_lockfiles(tmp_path)
    assert result["findings"] == []
    assert result["status"] == PASS


# Node: package.json + package-lock.json


@pytest.mark.parametrize("version", [2, 3])
def test_node_lockfile_version_passes(tmp_path: Path, version: int) -> None:
    write(tmp_path, "package.json", "{}")
    write(tmp_path, "package-lock.json", json.dumps({"lockfileVersion": version}))
    result = audit_lockfiles(tmp_path)
    assert result["status"] == PASS
    finding = only_finding(result)
    assert finding["ecosystem"] == "node"
    assert finding["status"] == PASS
    assert finding["path"] == "package-lock.json"


def test_node_missing_lock_fails(tmp_path: Path) -> None:
    write(tmp_path, "package.json", "{}")
    result = audit_lockfiles(tmp_path)
    assert result["status"] == FAIL
    finding = only_finding(result)
    assert finding["ecosystem"] == "node"
    assert finding["status"] == FAIL
    assert finding["path"] == "package-lock.json"


def test_node_lock_directory_is_treated_as_missing(tmp_path: Path) -> None:
    write(tmp_path, "package.json", "{}")
    (tmp_path / "package-lock.json").mkdir()
    result = audit_lockfiles(tmp_path)
    assert result["status"] == FAIL
    assert only_finding(result)["path"] == "package-lock.json"


@pytest.mark.parametrize(
    "text",
    [
        json.dumps({"lockfileVersion": 1}),
        json.dumps({"name": "app"}),
        "{not json",
        json.dumps([{"lockfileVersion": 2}]),
        json.dumps({"lockfileVersion": "2"}),
        json.dumps({"lockfileVersion": True}),
        json.dumps({"lockfileVersion": None}),
    ],
)
def test_node_invalid_lock_warns(tmp_path: Path, text: str) -> None:
    write(tmp_path, "package.json", "{}")
    write(tmp_path, "package-lock.json", text)
    result = audit_lockfiles(tmp_path)
    assert result["status"] == WARN
    finding = only_finding(result)
    assert finding["status"] == WARN
    assert finding["path"] == "package-lock.json"


def test_node_float_lockfile_version_passes(tmp_path: Path) -> None:
    write(tmp_path, "package.json", "{}")
    write(tmp_path, "package-lock.json", json.dumps({"lockfileVersion": 2.0}))
    result = audit_lockfiles(tmp_path)
    assert result["status"] == PASS
    assert only_finding(result)["status"] == PASS


def test_package_lock_without_package_json_has_no_finding(tmp_path: Path) -> None:
    write(tmp_path, "package-lock.json", json.dumps({"lockfileVersion": 3}))
    result = audit_lockfiles(tmp_path)
    assert result["findings"] == []
    assert result["status"] == PASS


# Go: go.mod + go.sum


@pytest.mark.parametrize("text", ["", "example.com/app v1.0.0 h1:abc=\n"])
def test_go_sum_present_passes(tmp_path: Path, text: str) -> None:
    write(tmp_path, "go.mod", "module example.com/app\n")
    write(tmp_path, "go.sum", text)
    result = audit_lockfiles(tmp_path)
    assert result["status"] == PASS
    assert result["findings"] == [
        {
            "ecosystem": "go",
            "status": PASS,
            "path": "go.sum",
            "message": "go.sum is present",
        }
    ]


def test_go_missing_sum_fails(tmp_path: Path) -> None:
    write(tmp_path, "go.mod", "module example.com/app\n")
    result = audit_lockfiles(tmp_path)
    assert result["status"] == FAIL
    finding = only_finding(result)
    assert finding["ecosystem"] == "go"
    assert finding["status"] == FAIL
    assert finding["path"] == "go.sum"


def test_go_sum_directory_is_treated_as_missing(tmp_path: Path) -> None:
    write(tmp_path, "go.mod", "")
    (tmp_path / "go.sum").mkdir()
    result = audit_lockfiles(tmp_path)
    assert result["status"] == FAIL
    assert only_finding(result)["path"] == "go.sum"


# combined status, summary, and ordering


def test_combined_fail_warn_pass_overall_fail(tmp_path: Path) -> None:
    write(tmp_path, "pyproject.toml", "")
    write(tmp_path, "requirements.lock", "--hash=sha256:abc\n")
    write(tmp_path, "package.json", "{}")
    write(tmp_path, "package-lock.json", json.dumps({"lockfileVersion": 1}))
    write(tmp_path, "go.mod", "")
    result = audit_lockfiles(tmp_path)
    assert result["status"] == FAIL
    assert result["summary"] == {"pass": 1, "warn": 1, "fail": 1}
    assert [f["ecosystem"] for f in result["findings"]] == ["python", "node", "go"]
    assert [f["status"] for f in result["findings"]] == [PASS, WARN, FAIL]


def test_warn_only_overall_warn(tmp_path: Path) -> None:
    write(tmp_path, "pyproject.toml", "")
    write(tmp_path, "requirements.lock", "app==1.0\n")
    result = audit_lockfiles(tmp_path)
    assert result["status"] == WARN
    assert result["summary"] == {"pass": 0, "warn": 1, "fail": 0}


# repository root errors


def test_missing_root_returns_repository_failure(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    result = audit_lockfiles(missing)
    assert result == {
        "root": str(missing),
        "status": FAIL,
        "findings": [
            {
                "ecosystem": "repository",
                "status": FAIL,
                "path": ".",
                "message": "repository root is not an existing directory",
            }
        ],
        "summary": {"pass": 0, "warn": 0, "fail": 1},
    }


def test_root_that_is_a_file_fails(tmp_path: Path) -> None:
    root_file = write(tmp_path, "file.txt", "x")
    result = audit_lockfiles(root_file)
    assert result["status"] == FAIL
    assert only_finding(result)["ecosystem"] == "repository"


# filesystem safety


def test_symlinked_lock_files_are_treated_as_missing(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    target = write(outside, "lock.txt", "--hash=sha256:abc\n")
    root = tmp_path / "repo"
    root.mkdir()
    write(root, "pyproject.toml", "")
    write(root, "package.json", "{}")
    write(root, "go.mod", "")
    os.symlink(target, root / "requirements.lock")
    os.symlink(target, root / "package-lock.json")
    os.symlink(target, root / "go.sum")
    result = audit_lockfiles(root)
    assert [f["status"] for f in result["findings"]] == [FAIL, FAIL, FAIL]
    assert [f["path"] for f in result["findings"]] == [
        "requirements.lock",
        "package-lock.json",
        "go.sum",
    ]


def test_symlinked_markers_do_not_count(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = write(outside, "pyproject.toml", "")
    root = tmp_path / "repo"
    root.mkdir()
    os.symlink(marker, root / "pyproject.toml")
    result = audit_lockfiles(root)
    assert result["findings"] == []
    assert result["status"] == PASS


def test_marker_directories_do_not_count(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").mkdir()
    (tmp_path / "package.json").mkdir()
    (tmp_path / "go.mod").mkdir()
    result = audit_lockfiles(tmp_path)
    assert result["findings"] == []
    assert result["status"] == PASS


def test_nested_markers_are_not_audited(tmp_path: Path) -> None:
    write(tmp_path, "sub/pyproject.toml", "")
    write(tmp_path, "sub/package.json", "{}")
    write(tmp_path, "sub/go.mod", "")
    assert audit_lockfiles(tmp_path)["findings"] == []


# determinism and input types


def test_two_calls_are_equal_and_json_serializable(tmp_path: Path) -> None:
    write(tmp_path, "pyproject.toml", "")
    write(tmp_path, "requirements.lock", "--hash=sha256:abc\n")
    write(tmp_path, "package.json", "{}")
    write(tmp_path, "package-lock.json", "{}")
    first = audit_lockfiles(tmp_path)
    second = audit_lockfiles(tmp_path)
    assert first == second
    assert json.loads(json.dumps(first)) == first


def test_root_accepts_str_and_path(tmp_path: Path) -> None:
    write(tmp_path, "go.mod", "")
    write(tmp_path, "go.sum", "")
    from_path = audit_lockfiles(tmp_path)
    from_str = audit_lockfiles(str(tmp_path))
    assert from_path == from_str
    assert from_str["root"] == str(tmp_path)