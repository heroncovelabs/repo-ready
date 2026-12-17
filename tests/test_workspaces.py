import json
import os
from pathlib import Path

import pytest

from repo_ready.workspaces import WorkspaceMember, discover_workspaces


def write(root: Path, relpath: str, text: str) -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def node_package(root: Path, relpath: str, name: str | None = None) -> None:
    write(root, f"{relpath}/package.json", json.dumps({"name": name} if name else {}))


def keys(members: list[WorkspaceMember]) -> list[tuple[str, str]]:
    return [(m.ecosystem, m.root_relpath) for m in members]


def test_no_manifests_yields_nothing(tmp_path):
    assert discover_workspaces(tmp_path) == []


def test_pnpm_workspace_block_and_flow_sequences(tmp_path):
    write(
        tmp_path,
        "pnpm-workspace.yaml",
        "# comment\npackages:\n  - 'packages/*'\n  - \"apps/web\"  # trailing\n- tools\ncatalog:\n  - ignored\n",
    )
    node_package(tmp_path, "packages/a", "@x/a")
    node_package(tmp_path, "packages/b")
    node_package(tmp_path, "apps/web", "web")
    node_package(tmp_path, "tools", "tools")
    node_package(tmp_path, "ignored", "ignored")
    (tmp_path / "packages" / "no-manifest").mkdir()

    assert discover_workspaces(tmp_path) == [
        WorkspaceMember("node", "web", "apps/web", "apps/web/package.json"),
        WorkspaceMember("node", "@x/a", "packages/a", "packages/a/package.json"),
        WorkspaceMember("node", "b", "packages/b", "packages/b/package.json"),
        WorkspaceMember("node", "tools", "tools", "tools/package.json"),
    ]

    write(tmp_path, "pnpm-workspace.yaml", "packages: ['apps/*', tools]\n")
    assert keys(discover_workspaces(tmp_path)) == [("node", "apps/web"), ("node", "tools")]


def test_pnpm_negated_patterns_are_excluded(tmp_path):
    write(tmp_path, "pnpm-workspace.yaml", "packages:\n  - 'packages/**'\n  - '!**/test/**'\n")
    node_package(tmp_path, "packages/a")
    node_package(tmp_path, "packages/a/test/fixture")
    node_package(tmp_path, "packages/nested/b")

    assert keys(discover_workspaces(tmp_path)) == [
        ("node", "packages/a"),
        ("node", "packages/nested/b"),
    ]


@pytest.mark.parametrize(
    "workspaces",
    [["packages/*", "!packages/skip"], {"packages": ["packages/*", "!packages/skip"]}],
)
def test_package_json_workspaces_list_and_object(tmp_path, workspaces):
    write(tmp_path, "package.json", json.dumps({"name": "root", "workspaces": workspaces}))
    node_package(tmp_path, "packages/one", "one")
    node_package(tmp_path, "packages/skip", "skip")

    assert discover_workspaces(tmp_path) == [
        WorkspaceMember("node", "one", "packages/one", "packages/one/package.json"),
    ]


def test_pnpm_and_package_json_members_are_deduplicated(tmp_path):
    write(tmp_path, "pnpm-workspace.yaml", "packages:\n  - packages/*\n  - ./packages/a\n")
    write(tmp_path, "package.json", json.dumps({"workspaces": ["packages/a", "packages/*/"]}))
    node_package(tmp_path, "packages/a", "a")

    assert discover_workspaces(tmp_path) == [
        WorkspaceMember("node", "a", "packages/a", "packages/a/package.json"),
    ]


def test_cargo_workspace_members_and_exclude(tmp_path):
    write(
        tmp_path,
        "Cargo.toml",
        '[workspace]\nmembers = ["crates/*", "cli"]\nexclude = ["crates/old"]\n',
    )
    write(tmp_path, "crates/core/Cargo.toml", '[package]\nname = "core"\n')
    write(tmp_path, "crates/old/Cargo.toml", '[package]\nname = "old"\n')
    write(tmp_path, "cli/Cargo.toml", "[package]\n")

    assert discover_workspaces(tmp_path) == [
        WorkspaceMember("rust", "cli", "cli", "cli/Cargo.toml"),
        WorkspaceMember("rust", "core", "crates/core", "crates/core/Cargo.toml"),
    ]


def test_go_work_use_block_and_lines(tmp_path):
    write(
        tmp_path,
        "go.work",
        "go 1.22\n\nuse ./tools // single\nuse (\n\t.\n\t./svc/api\n\t\"./svc/web\"\n\t// ./svc/old\n)\n",
    )
    write(tmp_path, "go.mod", "module example.com/root\n")
    write(tmp_path, "tools/go.mod", "module example.com/tools\n")
    write(tmp_path, "svc/api/go.mod", "// header\nmodule example.com/api\n")
    write(tmp_path, "svc/web/go.mod", "go 1.22\n")
    write(tmp_path, "svc/old/go.mod", "module example.com/old\n")

    assert discover_workspaces(tmp_path) == [
        WorkspaceMember("go", "example.com/root", ".", "go.mod"),
        WorkspaceMember("go", "example.com/api", "svc/api", "svc/api/go.mod"),
        WorkspaceMember("go", "web", "svc/web", "svc/web/go.mod"),
        WorkspaceMember("go", "example.com/tools", "tools", "tools/go.mod"),
    ]


def test_uv_workspace_members_and_exclude(tmp_path):
    write(
        tmp_path,
        "pyproject.toml",
        '[project]\nname = "root"\n\n[tool.uv.workspace]\n'
        'members = ["libs/*"]\nexclude = ["libs/legacy"]\n',
    )
    write(tmp_path, "libs/alpha/pyproject.toml", '[project]\nname = "alpha"\n')
    write(tmp_path, "libs/legacy/pyproject.toml", '[project]\nname = "legacy"\n')

    assert discover_workspaces(tmp_path) == [
        WorkspaceMember("python", "alpha", "libs/alpha", "libs/alpha/pyproject.toml"),
    ]


def test_traversal_and_absolute_patterns_are_rejected(tmp_path):
    repo = tmp_path / "repo"
    node_package(tmp_path, "outside", "outside")
    write(
        repo,
        "package.json",
        json.dumps({"workspaces": ["../outside", "packages/../../outside", str(tmp_path / "outside"), "*/.."]}),
    )
    node_package(repo, "packages/a")

    assert discover_workspaces(repo) == []


def test_symlinks_escaping_root_are_rejected(tmp_path):
    repo = tmp_path / "repo"
    node_package(tmp_path, "outside", "outside")
    write(tmp_path, "secret/package.json", json.dumps({"name": "secret"}))
    write(repo, "pnpm-workspace.yaml", "packages:\n  - packages/*\n")
    node_package(repo, "packages/inside", "inside")
    (repo / "packages" / "evil").symlink_to(tmp_path / "outside", target_is_directory=True)
    (repo / "packages" / "leaky").mkdir()
    (repo / "packages" / "leaky" / "package.json").symlink_to(tmp_path / "secret" / "package.json")
    (repo / "packages" / "alias").symlink_to(repo / "packages" / "inside", target_is_directory=True)

    assert discover_workspaces(repo) == [
        WorkspaceMember("node", "inside", "packages/inside", "packages/inside/package.json"),
    ]


def test_root_manifest_symlinked_outside_is_ignored(tmp_path):
    repo = tmp_path / "repo"
    write(tmp_path, "Cargo.toml", '[workspace]\nmembers = ["crates/*"]\n')
    write(repo, "crates/a/Cargo.toml", '[package]\nname = "a"\n')
    os.symlink(tmp_path / "Cargo.toml", repo / "Cargo.toml")

    assert discover_workspaces(repo) == []


def test_malformed_manifests_are_ignored(tmp_path):
    write(tmp_path, "package.json", "{not json")
    write(tmp_path, "Cargo.toml", "[workspace\nmembers = ")
    write(tmp_path, "pyproject.toml", '[tool.uv]\nworkspace = "libs/*"\n')
    write(tmp_path, "pnpm-workspace.yaml", "packages: 42\n")
    write(tmp_path, "go.work", "use (\n")
    node_package(tmp_path, "packages/a")
    write(tmp_path, "libs/x/pyproject.toml", '[project]\nname = "x"\n')

    assert discover_workspaces(tmp_path) == []


def test_malformed_member_manifest_falls_back_to_directory_name(tmp_path):
    write(tmp_path, "package.json", json.dumps({"workspaces": {"packages": ["pkgs/*", 7]}}))
    write(tmp_path, "pkgs/broken/package.json", "[")
    write(tmp_path, "pkgs/numeric/package.json", json.dumps({"name": 3}))

    assert [m.name for m in discover_workspaces(tmp_path)] == ["broken", "numeric"]


def test_results_are_sorted_by_ecosystem_then_path(tmp_path):
    write(tmp_path, "package.json", json.dumps({"workspaces": ["z", "a"]}))
    write(tmp_path, "Cargo.toml", '[workspace]\nmembers = ["m"]\n')
    write(tmp_path, "go.work", "use ./b\n")
    write(
        tmp_path,
        "pyproject.toml",
        '[tool.uv.workspace]\nmembers = ["p2", "p1"]\n',
    )
    node_package(tmp_path, "z")
    node_package(tmp_path, "a")
    write(tmp_path, "m/Cargo.toml", '[package]\nname = "m"\n')
    write(tmp_path, "b/go.mod", "module b\n")
    write(tmp_path, "p1/pyproject.toml", '[project]\nname = "p1"\n')
    write(tmp_path, "p2/pyproject.toml", '[project]\nname = "p2"\n')

    expected = [
        ("go", "b"),
        ("node", "a"),
        ("node", "z"),
        ("python", "p1"),
        ("python", "p2"),
        ("rust", "m"),
    ]
    assert keys(discover_workspaces(tmp_path)) == expected
    assert keys(discover_workspaces(tmp_path)) == expected
