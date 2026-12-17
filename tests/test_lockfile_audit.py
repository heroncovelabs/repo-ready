import dataclasses
import json
import os
from pathlib import Path

import pytest

from repo_ready.lockfile_audit import LockFinding, audit_lockfiles

HASH = "--hash=sha256:" + "a" * 64
INTEGRITY = "sha512-" + "b" * 86 + "=="


def write(root: Path, relpath: str, text: str) -> Path:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_package_lock(root: Path, packages: dict, version: object = 3) -> None:
    data = {"name": "app", "lockfileVersion": version, "packages": {"": {"name": "app"}, **packages}}
    write(root, "package-lock.json", json.dumps(data))


def registry(name: str, **extra: object) -> dict:
    entry = {
        "version": "1.0.0",
        "resolved": f"https://registry.npmjs.org/{name}/-/{name}-1.0.0.tgz",
        "integrity": INTEGRITY,
    }
    entry.update(extra)
    return entry


def keys(root: Path) -> list[tuple[str, str, str, int]]:
    return [(f.rule_id, f.severity, f.relpath, f.line) for f in audit_lockfiles(root)]


def test_finding_is_frozen() -> None:
    finding = LockFinding("LOCK001", "error", "requirements.lock", 1, "m")
    with pytest.raises(dataclasses.FrozenInstanceError):
        finding.line = 2  # type: ignore[misc]


def test_empty_repository_has_no_findings(tmp_path: Path) -> None:
    assert audit_lockfiles(tmp_path) == []


def test_missing_repository_root_has_no_findings(tmp_path: Path) -> None:
    assert audit_lockfiles(tmp_path / "missing") == []


# requirements.lock


def test_clean_requirements_lock(tmp_path: Path) -> None:
    write(
        tmp_path,
        "requirements.lock",
        "# header comment\n"
        "--index-url https://user:s3cret@pypi.internal/simple\n"
        "\n"
        f"pytest==9.1.1 {HASH}\n"
        f"Foo_Bar[extra]===2.0 ; python_version < '3.12' {HASH}  # trailing\n"
        f"pluggy==1.6.0 \\\n    {HASH} \\\n    {HASH}\n"
        f"wheelpkg @ https://files.example.com/wheelpkg-1.0-py3-none-any.whl {HASH}\n",
    )
    assert audit_lockfiles(tmp_path) == []


def test_requirements_missing_hash_and_floating_specs(tmp_path: Path) -> None:
    write(
        tmp_path,
        "requirements.lock",
        "pytest==9.1.1\n"
        f"requests>=2.0 {HASH}\n"
        "flask\n"
        f"django==4.* {HASH}\n"
        f"attrs==23.1,<24 {HASH}\n"
        f"empty==1.0 --hash=\n"
        "-e ./local\n",
    )
    assert keys(tmp_path) == [
        ("LOCK001", "error", "requirements.lock", 1),
        ("LOCK002", "error", "requirements.lock", 2),
        ("LOCK001", "error", "requirements.lock", 3),
        ("LOCK002", "error", "requirements.lock", 3),
        ("LOCK002", "error", "requirements.lock", 4),
        ("LOCK002", "error", "requirements.lock", 5),
        ("LOCK001", "error", "requirements.lock", 6),
        ("LOCK002", "error", "requirements.lock", 7),
    ]
    messages = [f.message for f in audit_lockfiles(tmp_path)]
    assert messages[0] == "pytest has no --hash= digest"
    assert messages[1] == "requests is not pinned to an exact version"


def test_continuation_reports_start_line(tmp_path: Path) -> None:
    write(tmp_path, "requirements.lock", "# c\nfoo>=1 \\\n    --hash=sha256:abc\n")
    assert keys(tmp_path) == [("LOCK002", "error", "requirements.lock", 2)]


def test_trailing_continuation_at_eof(tmp_path: Path) -> None:
    write(tmp_path, "requirements.lock", "foo==1.0 \\")
    assert keys(tmp_path) == [("LOCK001", "error", "requirements.lock", 1)]


def test_empty_and_comment_only_requirements(tmp_path: Path) -> None:
    write(tmp_path, "requirements.lock", "")
    assert audit_lockfiles(tmp_path) == []
    write(tmp_path, "requirements.lock", "# only comments\n\n   \n")
    assert audit_lockfiles(tmp_path) == []


def test_unparseable_and_binary_requirements_do_not_crash(tmp_path: Path) -> None:
    (tmp_path / "requirements.lock").write_bytes(b"\xff\xfe ==1.0\n")
    findings = audit_lockfiles(tmp_path)
    assert [(f.rule_id, f.line) for f in findings] == [("LOCK001", 1), ("LOCK002", 1)]
    assert all("<unparseable>" in f.message for f in findings)


def test_secrets_are_not_echoed(tmp_path: Path) -> None:
    write(
        tmp_path,
        "requirements.lock",
        "--extra-index-url https://token:hunter2@pypi.internal/simple\n"
        "private @ https://token:hunter2@files.internal/private.whl\n",
    )
    write_package_lock(
        tmp_path,
        {"node_modules/secret": {"version": "1.0.0", "resolved": "https://token:hunter2@npm.internal/s.tgz"}},
    )
    findings = audit_lockfiles(tmp_path)
    assert [f.rule_id for f in findings] == ["LOCK005", "LOCK001"]
    assert all("hunter2" not in f.message for f in findings)


# package-lock.json


def test_clean_package_lock(tmp_path: Path) -> None:
    write_package_lock(
        tmp_path,
        {
            "node_modules/a": registry("a"),
            "node_modules/local": {"version": "1.0.0", "resolved": "file:../local"},
            "node_modules/linked": {"resolved": "packages/linked", "link": True},
            "node_modules/a/node_modules/bundled": {"version": "1.0.0", "inBundle": True},
        },
    )
    assert audit_lockfiles(tmp_path) == []


@pytest.mark.parametrize("version", [1, 2, 0, "3", None, True])
def test_old_or_invalid_lockfile_version(tmp_path: Path, version: object) -> None:
    write_package_lock(tmp_path, {}, version=version)
    assert keys(tmp_path) == [("LOCK003", "warn", "package-lock.json", 0)]


def test_missing_lockfile_version(tmp_path: Path) -> None:
    write(tmp_path, "package-lock.json", "{}")
    findings = audit_lockfiles(tmp_path)
    assert [f.rule_id for f in findings] == ["LOCK003"]
    assert "missing" in findings[0].message


def test_newer_lockfile_version_is_accepted(tmp_path: Path) -> None:
    write_package_lock(tmp_path, {}, version=4)
    assert audit_lockfiles(tmp_path) == []


def test_missing_integrity(tmp_path: Path) -> None:
    no_integrity = registry("b")
    del no_integrity["integrity"]
    write_package_lock(
        tmp_path,
        {
            "node_modules/a": registry("a"),
            "node_modules/c": {"version": "1.0.0"},
            "node_modules/b": no_integrity,
            "node_modules/d": registry("d", integrity=""),
            "node_modules/e": "not-an-object",
        },
    )
    findings = audit_lockfiles(tmp_path)
    assert [(f.rule_id, f.severity, f.message) for f in findings] == [
        ("LOCK005", "error", "node_modules/b has no integrity hash"),
        ("LOCK005", "error", "node_modules/c has no integrity hash"),
        ("LOCK005", "error", "node_modules/d has no integrity hash"),
    ]


def test_darwin_arm64_without_linux_x64(tmp_path: Path) -> None:
    write_package_lock(
        tmp_path,
        {
            "node_modules/@esbuild/darwin-arm64": registry("darwin-arm64", optional=True),
            "node_modules/fsevents-like": registry("x", os=["darwin"], cpu=["arm64"]),
            "node_modules/plain": registry("plain"),
        },
    )
    findings = audit_lockfiles(tmp_path)
    assert [(f.rule_id, f.severity) for f in findings] == [("LOCK004", "warn")]
    assert findings[0].message == (
        "darwin-arm64 packages without a linux-x64 counterpart: "
        "node_modules/@esbuild/darwin-arm64, node_modules/fsevents-like"
    )


@pytest.mark.parametrize(
    "linux_entry",
    [
        ("node_modules/@esbuild/linux-x64", registry("linux-x64")),
        ("node_modules/native", registry("native", os=["linux", "darwin"], cpu=["x64", "arm64"])),
    ],
)
def test_darwin_arm64_with_linux_x64_is_clean(tmp_path: Path, linux_entry: tuple[str, dict]) -> None:
    path, entry = linux_entry
    write_package_lock(
        tmp_path,
        {"node_modules/@esbuild/darwin-arm64": registry("darwin-arm64"), path: entry},
    )
    assert audit_lockfiles(tmp_path) == []


def test_darwin_arm64_listing_is_bounded(tmp_path: Path) -> None:
    write_package_lock(
        tmp_path,
        {f"node_modules/@p{i}/darwin-arm64": registry(f"p{i}") for i in range(7)},
    )
    (finding,) = audit_lockfiles(tmp_path)
    assert finding.message.endswith("node_modules/@p4/darwin-arm64 and 2 more")


def test_malformed_os_cpu_fields_are_ignored(tmp_path: Path) -> None:
    write_package_lock(tmp_path, {"node_modules/x": registry("x", os="darwin", cpu=None)})
    assert audit_lockfiles(tmp_path) == []


@pytest.mark.parametrize("text", ["", "{not json", "[]", "null", "42"])
def test_malformed_package_lock(tmp_path: Path, text: str) -> None:
    write(tmp_path, "package-lock.json", text)
    assert keys(tmp_path) == [("LOCK006", "error", "package-lock.json", 0)]


def test_non_object_packages_section_is_ignored(tmp_path: Path) -> None:
    write(tmp_path, "package-lock.json", json.dumps({"lockfileVersion": 3, "packages": []}))
    assert audit_lockfiles(tmp_path) == []


# go.sum / Cargo.lock presence


def test_go_mod_without_go_sum(tmp_path: Path) -> None:
    write(tmp_path, "go.mod", "module example.com/app\n")
    assert keys(tmp_path) == [("LOCK007", "error", "go.mod", 0)]
    write(tmp_path, "go.sum", "")
    assert audit_lockfiles(tmp_path) == []


def test_cargo_toml_without_cargo_lock(tmp_path: Path) -> None:
    write(tmp_path, "Cargo.toml", "[package]\nname = 'app'\n")
    assert keys(tmp_path) == [("LOCK008", "error", "Cargo.toml", 0)]
    write(tmp_path, "Cargo.lock", "version = 3\n")
    assert audit_lockfiles(tmp_path) == []


def test_lock_without_manifest_is_clean(tmp_path: Path) -> None:
    write(tmp_path, "go.sum", "")
    write(tmp_path, "Cargo.lock", "")
    assert audit_lockfiles(tmp_path) == []


def test_lock_directory_does_not_count_as_present(tmp_path: Path) -> None:
    write(tmp_path, "go.mod", "module x\n")
    (tmp_path / "go.sum").mkdir()
    (tmp_path / "requirements.lock").mkdir()
    assert keys(tmp_path) == [("LOCK007", "error", "go.mod", 0)]


def test_nested_files_are_not_audited(tmp_path: Path) -> None:
    write(tmp_path, "sub/go.mod", "module x\n")
    write(tmp_path, "sub/requirements.lock", "flask\n")
    assert audit_lockfiles(tmp_path) == []


def test_symlinked_lock_files_are_not_read(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = write(outside, "secret.txt", "flask\n")
    root = tmp_path / "repo"
    root.mkdir()
    os.symlink(secret, root / "requirements.lock")
    os.symlink(secret, root / "package-lock.json")
    assert audit_lockfiles(root) == []


# ordering and determinism


def test_sorted_deduplicated_and_deterministic(tmp_path: Path) -> None:
    write(tmp_path, "requirements.lock", "flask\nflask\n")
    write(tmp_path, "go.mod", "module x\n")
    write(tmp_path, "Cargo.toml", "[package]\n")
    write_package_lock(tmp_path, {"node_modules/@x/darwin-arm64": {"version": "1.0.0"}}, version=2)
    findings = audit_lockfiles(tmp_path)
    assert [(f.relpath, f.line, f.rule_id) for f in findings] == [
        ("Cargo.toml", 0, "LOCK008"),
        ("go.mod", 0, "LOCK007"),
        ("package-lock.json", 0, "LOCK003"),
        ("package-lock.json", 0, "LOCK004"),
        ("package-lock.json", 0, "LOCK005"),
        ("requirements.lock", 1, "LOCK001"),
        ("requirements.lock", 1, "LOCK002"),
        ("requirements.lock", 2, "LOCK001"),
        ("requirements.lock", 2, "LOCK002"),
    ]
    assert all(isinstance(f, LockFinding) for f in findings)
    assert findings == audit_lockfiles(tmp_path)
    assert audit_lockfiles(str(tmp_path)) == findings  # type: ignore[arg-type]
