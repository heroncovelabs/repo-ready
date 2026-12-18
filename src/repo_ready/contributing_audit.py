"""Audit contributor-facing documents in a repository (stdlib only).

Checks performed:

* ``CONTRIBUTING.md`` present (repo root or ``.github/``) and non-empty.
* Issue templates under ``.github/ISSUE_TEMPLATE/`` (a directory holding at
  least one ``.md``, ``.yml`` or ``.yaml`` file), or a legacy
  ``.github/ISSUE_TEMPLATE.md`` file.
* Pull request template: ``.github/PULL_REQUEST_TEMPLATE.md`` or a
  ``.github/PULL_REQUEST_TEMPLATE/`` directory with a template file.
* ``CODE_OF_CONDUCT.md`` present (repo root or ``.github/``).

Each check contributes weighted points to a structured checklist score.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

TEMPLATE_SUFFIXES = (".md", ".yml", ".yaml")

# (id, label, points, description)
CHECK_SPECS = (
    ("contributing", "CONTRIBUTING.md present", 3,
     "CONTRIBUTING.md exists at the root or under .github/ and is non-empty"),
    ("issue_template", "Issue template present", 2,
     "Issue templates exist under .github/ISSUE_TEMPLATE/ or .github/ISSUE_TEMPLATE.md"),
    ("pr_template", "Pull request template present", 2,
     "PULL_REQUEST_TEMPLATE.md or PULL_REQUEST_TEMPLATE/ exists under .github/"),
    ("code_of_conduct", "CODE_OF_CONDUCT.md present", 3,
     "CODE_OF_CONDUCT.md exists at the root or under .github/"),
)


def _is_nonempty_file(path: str) -> bool:
    return os.path.isfile(path) and os.path.getsize(path) > 0


def _template_files(directory: str) -> List[str]:
    """Return sorted template file names in ``directory`` (empty if absent)."""
    if not os.path.isdir(directory):
        return []
    names = []
    for name in sorted(os.listdir(directory)):
        full = os.path.join(directory, name)
        if os.path.isfile(full) and name.lower().endswith(TEMPLATE_SUFFIXES):
            names.append(name)
    return names


def _check_contributing(root: str) -> Dict[str, Any]:
    for rel in ("CONTRIBUTING.md", os.path.join(".github", "CONTRIBUTING.md")):
        if _is_nonempty_file(os.path.join(root, rel)):
            return {"passed": True, "detail": rel}
    return {"passed": False, "detail": "no non-empty CONTRIBUTING.md found"}


def _check_issue_template(root: str) -> Dict[str, Any]:
    gh = os.path.join(root, ".github")
    files = _template_files(os.path.join(gh, "ISSUE_TEMPLATE"))
    if files:
        return {"passed": True, "detail": [os.path.join(".github", "ISSUE_TEMPLATE", f) for f in files]}
    legacy = os.path.join(".github", "ISSUE_TEMPLATE.md")
    if _is_nonempty_file(os.path.join(root, legacy)):
        return {"passed": True, "detail": [legacy]}
    return {"passed": False, "detail": "no issue templates found under .github/"}


def _check_pr_template(root: str) -> Dict[str, Any]:
    gh = os.path.join(root, ".github")
    single = os.path.join(".github", "PULL_REQUEST_TEMPLATE.md")
    if _is_nonempty_file(os.path.join(root, single)):
        return {"passed": True, "detail": [single]}
    files = _template_files(os.path.join(gh, "PULL_REQUEST_TEMPLATE"))
    if files:
        return {"passed": True,
                "detail": [os.path.join(".github", "PULL_REQUEST_TEMPLATE", f) for f in files]}
    return {"passed": False, "detail": "no pull request template found under .github/"}


def _check_code_of_conduct(root: str) -> Dict[str, Any]:
    for rel in ("CODE_OF_CONDUCT.md", os.path.join(".github", "CODE_OF_CONDUCT.md")):
        if _is_nonempty_file(os.path.join(root, rel)):
            return {"passed": True, "detail": rel}
    return {"passed": False, "detail": "no non-empty CODE_OF_CONDUCT.md found"}


_CHECKERS = {
    "contributing": _check_contributing,
    "issue_template": _check_issue_template,
    "pr_template": _check_pr_template,
    "code_of_conduct": _check_code_of_conduct,
}


def audit_contributor_guides(root: Any) -> Dict[str, Any]:
    """Audit contributor guides under ``root`` and return a structured report.

    Returns a dict with:
      * ``root``: the audited path as a string
      * ``checklist``: list of ``{id, label, description, points, max_points,
        passed, earned, detail}`` entries in a fixed order
      * ``score``: points earned (int)
      * ``max_score``: total available points (int)
      * ``percent``: ``score / max_score * 100`` rounded to one decimal
      * ``missing``: ids of failed checks, in checklist order
      * ``complete``: True when every check passed

    Raises ``NotADirectoryError`` if ``root`` is not an existing directory.
    """
    root_str = os.fspath(root)
    if not os.path.isdir(root_str):
        raise NotADirectoryError(f"not a directory: {root_str}")

    checklist: List[Dict[str, Any]] = []
    score = 0
    max_score = 0
    missing: List[str] = []
    for check_id, label, points, description in CHECK_SPECS:
        result = _CHECKERS[check_id](root_str)
        passed = bool(result["passed"])
        earned = points if passed else 0
        score += earned
        max_score += points
        if not passed:
            missing.append(check_id)
        checklist.append({
            "id": check_id,
            "label": label,
            "description": description,
            "points": points,
            "max_points": points,
            "passed": passed,
            "earned": earned,
            "detail": result["detail"],
        })

    percent = round(score / max_score * 100, 1) if max_score else 0.0
    return {
        "root": root_str,
        "checklist": checklist,
        "score": score,
        "max_score": max_score,
        "percent": percent,
        "missing": missing,
        "complete": not missing,
    }
