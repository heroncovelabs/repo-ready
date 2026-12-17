import json
import re
from pathlib import Path

from repo_ready.cookbook import generate_setup_cookbook

PYPROJECT = '[project]\nname = "demo"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
HASHED_LOCK = "pytest==9.1.1 --hash=sha256:abc\n"
PACKAGE_JSON = json.dumps({"name": "web", "engines": {"node": ">=18"}, "scripts": {"test": "x"}})
GO_MOD = "module example.com/demo\n\ngo 1.22\n"
CARGO_TOML = '[package]\nname = "demo"\nversion = "0.1.0"\nrust-version = "1.75"\n'


def make_repo(root: Path, files: dict[str, str]) -> Path:
    for relpath, text in files.items():
        path = root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def jobs(workflow: str) -> list[str]:
    """Return job ids: the two-space-indented keys under ``jobs:``."""
    body = workflow.split("\njobs:\n", 1)[1]
    return re.findall(r"^  (\w+):$", body, re.MULTILINE)


def assert_least_privilege(workflow: str) -> None:
    assert "\npermissions:\n  contents: read\n" in workflow
    assert "write" not in workflow
    for line in workflow.splitlines():
        if "uses:" in line:
            ref = line.split("@", 1)[1].split()[0]
            assert len(ref) == 40, line


def test_python_repo(tmp_path):
    repo = make_repo(tmp_path, {"pyproject.toml": PYPROJECT, "requirements.lock": HASHED_LOCK})
    result = generate_setup_cookbook(repo)
    assert set(result) == {"contributing_md", "github_actions_yml"}
    md, yml = result["contributing_md"], result["github_actions_yml"]
    assert "### Python" in md
    assert "Python 3.11" in md
    assert "python -m pip install --require-hashes -r requirements.lock" in md
    assert "python -m pytest -q" in md
    assert jobs(yml) == ["python"]
    assert 'python-version: "3.11"' in yml
    assert "      - run: python -m pip install --require-hashes -r requirements.lock\n" in yml
    assert "      - run: python -m pytest -q\n" in yml
    assert_least_privilege(yml)


def test_python_without_lock_is_flagged_unpinned(tmp_path):
    repo = make_repo(tmp_path, {"pyproject.toml": '[project]\nname = "demo"\n'})
    md = generate_setup_cookbook(repo)["contributing_md"]
    assert "No requirements.lock found" in md
    assert "Python 3.12" in md
    assert "python -m unittest discover -s tests" in md


def test_npm_repo(tmp_path):
    repo = make_repo(tmp_path, {"package.json": PACKAGE_JSON, "package-lock.json": "{}"})
    result = generate_setup_cookbook(repo)
    md, yml = result["contributing_md"], result["github_actions_yml"]
    assert "### Node.js (npm)" in md
    assert "npm ci" in md and "npm test" in md
    assert jobs(yml) == ["node"]
    assert 'node-version: "18"' in yml
    assert "      - run: npm ci\n" in yml
    assert_least_privilege(yml)


def test_pnpm_workspace_repo(tmp_path):
    repo = make_repo(
        tmp_path,
        {
            "package.json": PACKAGE_JSON,
            "pnpm-workspace.yaml": "packages:\n  - packages/*\n",
            "pnpm-lock.yaml": "lockfileVersion: '9.0'\n",
        },
    )
    yml = generate_setup_cookbook(repo)["github_actions_yml"]
    assert "      - run: corepack enable\n" in yml
    assert "      - run: pnpm install --frozen-lockfile\n" in yml
    assert "      - run: pnpm test\n" in yml
    assert "npm ci" not in yml


def test_go_repo(tmp_path):
    repo = make_repo(tmp_path, {"go.mod": GO_MOD, "go.sum": ""})
    result = generate_setup_cookbook(repo)
    md, yml = result["contributing_md"], result["github_actions_yml"]
    assert "Go 1.22" in md
    assert "go mod verify" in md
    assert jobs(yml) == ["go"]
    assert "go-version-file: go.mod" in yml
    assert "      - run: go test ./...\n" in yml
    assert_least_privilege(yml)


def test_rust_repo(tmp_path):
    repo = make_repo(tmp_path, {"Cargo.toml": CARGO_TOML, "Cargo.lock": ""})
    result = generate_setup_cookbook(repo)
    md, yml = result["contributing_md"], result["github_actions_yml"]
    assert "Rust 1.75" in md
    assert jobs(yml) == ["rust"]
    assert "      - run: rustup toolchain install 1.75 --profile minimal\n" in yml
    assert "      - run: cargo test --locked\n" in yml
    assert_least_privilege(yml)


def test_multi_language_repo_is_deterministic(tmp_path):
    files = {
        "pyproject.toml": PYPROJECT,
        "requirements.lock": HASHED_LOCK,
        "package.json": PACKAGE_JSON,
        "package-lock.json": "{}",
        "go.mod": GO_MOD,
        "Cargo.toml": CARGO_TOML,
    }
    first = generate_setup_cookbook(make_repo(tmp_path / "a", files))
    second = generate_setup_cookbook(make_repo(tmp_path / "b", dict(reversed(files.items()))))
    assert first == second
    assert jobs(first["github_actions_yml"]) == ["python", "node", "go", "rust"]
    md = first["contributing_md"]
    assert md.index("### Python") < md.index("### Node.js") < md.index("### Go") < md.index("### Rust")
    assert "No go.sum found" in md
    assert "cargo test\n" in md
    assert_least_privilege(first["github_actions_yml"])


def test_empty_repo(tmp_path):
    result = generate_setup_cookbook(tmp_path)
    assert "No supported ecosystem manifest" in result["contributing_md"]
    assert jobs(result["github_actions_yml"]) == ["noop"]
    assert_least_privilege(result["github_actions_yml"])
    assert result == generate_setup_cookbook(tmp_path)


def test_malformed_manifests_do_not_raise(tmp_path):
    repo = make_repo(
        tmp_path,
        {"pyproject.toml": "[project", "package.json": "{not json", "Cargo.toml": "= ="},
    )
    result = generate_setup_cookbook(repo)
    assert jobs(result["github_actions_yml"]) == ["python", "node", "rust"]
    assert "No `test` script" in result["contributing_md"]
