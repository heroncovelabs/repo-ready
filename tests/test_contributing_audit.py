import os

import pytest

from repo_ready.contributing_audit import audit_contributor_guides


def _write(root, rel, text="content\n"):
    path = os.path.join(str(root), rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _by_id(report):
    return {item["id"]: item for item in report["checklist"]}


def test_empty_repo_scores_zero(tmp_path):
    report = audit_contributor_guides(str(tmp_path))
    assert report["score"] == 0
    assert report["max_score"] == 10
    assert report["percent"] == 0.0
    assert report["complete"] is False
    assert report["missing"] == ["contributing", "issue_template", "pr_template", "code_of_conduct"]


def test_full_repo_scores_full(tmp_path):
    _write(tmp_path, "CONTRIBUTING.md")
    _write(tmp_path, ".github/ISSUE_TEMPLATE/bug.yml")
    _write(tmp_path, ".github/PULL_REQUEST_TEMPLATE.md")
    _write(tmp_path, "CODE_OF_CONDUCT.md")
    report = audit_contributor_guides(tmp_path)
    assert report["score"] == 10
    assert report["percent"] == 100.0
    assert report["complete"] is True
    assert report["missing"] == []


def test_checklist_structure_and_order(tmp_path):
    report = audit_contributor_guides(tmp_path)
    ids = [item["id"] for item in report["checklist"]]
    assert ids == ["contributing", "issue_template", "pr_template", "code_of_conduct"]
    for item in report["checklist"]:
        assert set(item) == {"id", "label", "description", "points", "max_points",
                             "passed", "earned", "detail"}
        assert item["earned"] == (item["points"] if item["passed"] else 0)
    assert report["root"] == str(tmp_path)


def test_contributing_in_github_dir_counts(tmp_path):
    _write(tmp_path, ".github/CONTRIBUTING.md", "# Contribute\n")
    item = _by_id(audit_contributor_guides(tmp_path))["contributing"]
    assert item["passed"] is True
    assert item["detail"] == os.path.join(".github", "CONTRIBUTING.md")


def test_empty_contributing_fails(tmp_path):
    _write(tmp_path, "CONTRIBUTING.md", "")
    item = _by_id(audit_contributor_guides(tmp_path))["contributing"]
    assert item["passed"] is False


def test_code_of_conduct_in_github_dir_counts(tmp_path):
    _write(tmp_path, ".github/CODE_OF_CONDUCT.md", "be nice\n")
    item = _by_id(audit_contributor_guides(tmp_path))["code_of_conduct"]
    assert item["passed"] is True


def test_empty_code_of_conduct_fails(tmp_path):
    _write(tmp_path, "CODE_OF_CONDUCT.md", "")
    assert _by_id(audit_contributor_guides(tmp_path))["code_of_conduct"]["passed"] is False


def test_issue_template_directory_lists_files(tmp_path):
    _write(tmp_path, ".github/ISSUE_TEMPLATE/a.md")
    _write(tmp_path, ".github/ISSUE_TEMPLATE/b.yaml")
    _write(tmp_path, ".github/ISSUE_TEMPLATE/notes.txt")
    item = _by_id(audit_contributor_guides(tmp_path))["issue_template"]
    assert item["passed"] is True
    assert item["detail"] == [
        os.path.join(".github", "ISSUE_TEMPLATE", "a.md"),
        os.path.join(".github", "ISSUE_TEMPLATE", "b.yaml"),
    ]


def test_issue_template_dir_without_templates_fails(tmp_path):
    _write(tmp_path, ".github/ISSUE_TEMPLATE/readme.txt")
    os.makedirs(os.path.join(str(tmp_path), ".github", "ISSUE_TEMPLATE", "sub.md"))
    item = _by_id(audit_contributor_guides(tmp_path))["issue_template"]
    assert item["passed"] is False


def test_legacy_issue_template_file_counts(tmp_path):
    _write(tmp_path, ".github/ISSUE_TEMPLATE.md", "legacy\n")
    assert _by_id(audit_contributor_guides(tmp_path))["issue_template"]["passed"] is True


def test_pr_template_directory_counts(tmp_path):
    _write(tmp_path, ".github/PULL_REQUEST_TEMPLATE/default.md")
    item = _by_id(audit_contributor_guides(tmp_path))["pr_template"]
    assert item["passed"] is True
    assert item["detail"] == [os.path.join(".github", "PULL_REQUEST_TEMPLATE", "default.md")]


def test_pr_template_wrong_location_fails(tmp_path):
    _write(tmp_path, "PULL_REQUEST_TEMPLATE.md")
    assert _by_id(audit_contributor_guides(tmp_path))["pr_template"]["passed"] is False


def test_partial_repo_score(tmp_path):
    _write(tmp_path, "CONTRIBUTING.md")
    _write(tmp_path, "CODE_OF_CONDUCT.md")
    report = audit_contributor_guides(tmp_path)
    assert report["score"] == 6
    assert report["percent"] == 60.0
    assert report["missing"] == ["issue_template", "pr_template"]
    assert report["complete"] is False


def test_accepts_pathlib_path(tmp_path):
    _write(tmp_path, "CONTRIBUTING.md")
    report = audit_contributor_guides(tmp_path)
    assert report["score"] == 3


def test_missing_root_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        audit_contributor_guides(os.path.join(str(tmp_path), "nope"))


def test_file_root_raises(tmp_path):
    _write(tmp_path, "file.txt")
    with pytest.raises(NotADirectoryError):
        audit_contributor_guides(os.path.join(str(tmp_path), "file.txt"))


def test_report_is_deterministic(tmp_path):
    _write(tmp_path, ".github/ISSUE_TEMPLATE/z.md")
    _write(tmp_path, ".github/ISSUE_TEMPLATE/a.md")
    assert audit_contributor_guides(tmp_path) == audit_contributor_guides(tmp_path)
