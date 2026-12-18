"""One-shot repository readiness audit combining the individual audits.

``run_full_repo_audit`` runs the license, hygiene, lockfile, documentation,
``.gitignore`` and CI workflow audits against a repository root, turns each
into a weighted pass/warn/fail check, grades the result with the scorecard
(letter grade A-F), builds a shields.io badge payload and ranks the five most
important fixes.  ``format_audit_terminal`` renders that report as plain text
for a terminal.

Every fix carries its own status; a check's status is the worst status of its
fixes (``pass`` when it has none).  Fixes are ranked failures first, then by
check weight and check order, and identical fixes reported by more than one
audit are listed once.  Only the standard library is used, nothing is
executed or fetched, and the same tree always yields an identical report.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .ci_badge import render_shield_json
from .docs_check import check_repo_docs
from .gitignore_audit import audit_gitignore
from .hygiene import ENV_FILE, LARGE_FILE, MISSING_GITIGNORE, PRIVATE_KEY, scan_repo_hygiene
from .license_audit import audit_license_compliance
from .lock_audit import audit_lockfiles
from .scorecard import compute_repo_scorecard
from .workflow_matrix import check_ci_workflows

__all__ = ["BADGE_LABEL", "MAX_TOP_FIXES", "format_audit_terminal", "run_full_repo_audit"]

BADGE_LABEL = "repo-ready"
MAX_TOP_FIXES = 5

PASS, WARN, FAIL = "pass", "warn", "fail"
_STATUS_RANK = {PASS: 0, WARN: 1, FAIL: 2}

ADD_LICENSE_FIX = "Add a LICENSE file (for example MIT or Apache-2.0) at the repository root"
ADD_GITIGNORE_FIX = "Add a .gitignore file at the repository root"


def run_full_repo_audit(root: str | Path) -> dict[str, Any]:
    """Audit the repository at ``root`` and return a readiness report.

    The report holds ``root``, the overall ``score`` (0-100) and ``grade``
    (A-F), status ``counts``, ``checks`` (one entry per audit, in a fixed
    order, each with ``name``, ``category``, ``weight``, ``status``,
    ``detail`` and ``fixes``), ``top_fixes`` (at most five ranked
    ``{"check", "status", "message"}`` entries), the full ``scorecard`` and a
    shields.io ``badge`` payload.  Raises ``NotADirectoryError`` when
    ``root`` is not a directory.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    checks = [
        _license_check(root_path),
        _hygiene_check(root_path),
        _lockfile_check(root_path),
        _docs_check(root_path),
        _gitignore_check(root_path),
        _workflow_check(root_path),
    ]
    scorecard = compute_repo_scorecard(
        [
            {
                "name": check["name"],
                "category": check["category"],
                "status": check["status"],
                "weight": check["weight"],
            }
            for check in checks
        ]
    )
    return {
        "root": str(root_path),
        "score": scorecard["score"],
        "grade": scorecard["grade"],
        "counts": scorecard["counts"],
        "checks": checks,
        "top_fixes": _top_fixes(checks),
        "scorecard": scorecard,
        "badge": render_shield_json(BADGE_LABEL, scorecard["score"], scorecard["grade"]),
    }


def format_audit_terminal(report: Mapping[str, Any]) -> str:
    """Render a report from :func:`run_full_repo_audit` as terminal text."""
    counts = report["counts"]
    lines = [
        f"Repository readiness: {report['root']}",
        f"Grade {report['grade']} - {report['score']:.1f}/100"
        f" ({counts['pass']} pass, {counts['warn']} warn, {counts['fail']} fail)",
        "",
        "Checks:",
    ]
    width = max((len(check["name"]) for check in report["checks"]), default=0)
    for check in report["checks"]:
        lines.append(
            f"  [{check['status'].upper():<4}] {check['name']:<{width}}  {check['detail']}"
        )

    lines += ["", "Top fixes:"]
    if report["top_fixes"]:
        for number, fix in enumerate(report["top_fixes"], start=1):
            lines.append(f"  {number}. [{fix['status'].upper()}] {fix['message']} ({fix['check']})")
    else:
        lines.append("  Nothing to fix - the repository is ready.")

    badge = report["badge"]
    lines += ["", f"Badge: {badge['label']} | {badge['message']} ({badge['color']})"]
    return "\n".join(lines) + "\n"


def _check(name: str, category: str, weight: int, detail: str, fixes: list[dict]) -> dict:
    status = max((fix["status"] for fix in fixes), key=_STATUS_RANK.__getitem__, default=PASS)
    return {
        "name": name,
        "category": category,
        "weight": weight,
        "status": status,
        "detail": detail,
        "fixes": fixes,
    }


def _fix(status: str, message: str) -> dict:
    return {"status": status, "message": message}


def _license_check(root: Path) -> dict:
    result = audit_license_compliance(root)
    if result["missing"]:
        fixes = [_fix(FAIL, ADD_LICENSE_FIX)]
    else:
        fixes = [_fix(WARN, f"Resolve license issue: {finding}") for finding in result["findings"]]
    detail = ", ".join(result["spdx_ids"]) or "no license detected"
    return _check("license", "legal", 2, detail, fixes)


def _hygiene_check(root: Path) -> dict:
    findings = scan_repo_hygiene(root)["findings"]
    fixes = []
    for finding in findings:
        path = finding["path"]
        if finding["rule"] == PRIVATE_KEY:
            fixes.append(_fix(FAIL, f"Remove the private key from {path} and rotate it"))
        elif finding["rule"] == ENV_FILE:
            fixes.append(_fix(FAIL, f"Stop committing {path} and keep secrets out of git"))
        elif finding["rule"] == LARGE_FILE:
            fixes.append(_fix(WARN, f"Move the large file {path} out of git or into Git LFS"))
        elif finding["rule"] == MISSING_GITIGNORE:
            fixes.append(_fix(WARN, ADD_GITIGNORE_FIX))
    detail = f"{len(findings)} finding(s)" if findings else "no committed secrets or large files"
    return _check("hygiene", "security", 3, detail, _unique(fixes))


def _lockfile_check(root: Path) -> dict:
    findings = audit_lockfiles(root)["findings"]
    fixes = [
        _fix(finding["status"], f"Fix {finding['path']}: {finding['message']}")
        for finding in findings
        if finding["status"] != PASS
    ]
    detail = (
        ", ".join(f"{finding['ecosystem']} {finding['status']}" for finding in findings)
        or "no lockfile ecosystems detected"
    )
    return _check("lockfiles", "dependencies", 2, detail, fixes)


def _docs_check(root: Path) -> dict:
    result = check_repo_docs(root)
    readme = result["readme"]
    fixes = []
    if not readme["exists"]:
        fixes.append(_fix(FAIL, "Add a README.md describing the project and how to use it"))
    elif not readme["non_empty"] or not readme["has_heading"]:
        fixes.append(_fix(FAIL, f"Give {readme['path']} a title heading and project description"))
    for link in result["broken_links"]:
        fixes.append(
            _fix(FAIL, f"Fix the broken README link to {link['target']} (line {link['line']})")
        )
    if result["license"] is None:
        fixes.append(_fix(FAIL, ADD_LICENSE_FIX))
    if not result["community_docs"]:
        fixes.append(_fix(WARN, "Add a CONTRIBUTING.md or SECURITY.md document"))
    detail = f"{len(result['errors'])} error(s), {len(result['warnings'])} warning(s)"
    return _check("docs", "docs", 1, detail, fixes)


def _gitignore_check(root: Path) -> dict:
    result = audit_gitignore(root)
    if not result["gitignore_present"]:
        fixes = [_fix(FAIL, ADD_GITIGNORE_FIX)]
    elif result["missing"]:
        fixes = [_fix(WARN, f"Add missing .gitignore patterns: {', '.join(result['missing'])}")]
    else:
        fixes = []
    detail = f"{len(result['present'])}/{len(result['required'])} required patterns covered"
    return _check("gitignore", "hygiene", 1, detail, fixes)


def _workflow_check(root: Path) -> dict:
    result = check_ci_workflows(root)
    summary = result["summary"]
    if not summary["files"]:
        fixes = [_fix(WARN, "Add a CI workflow under .github/workflows")]
    else:
        fixes = [_fix(WARN, f"Harden CI: {warning}") for warning in result["warnings"]]
    detail = (
        f"{summary['files']} workflow(s), {len(result['warnings'])} warning(s)"
        if summary["files"]
        else "no CI workflows found"
    )
    return _check("ci-workflows", "ci", 1, detail, fixes)


def _unique(fixes: list[dict]) -> list[dict]:
    """Drop repeated fix messages, keeping the first occurrence."""
    seen: set[str] = set()
    unique = []
    for fix in fixes:
        if fix["message"] not in seen:
            seen.add(fix["message"])
            unique.append(fix)
    return unique


def _top_fixes(checks: list[dict]) -> list[dict]:
    """Rank every fix (failures first, heavier checks first) and keep the top five."""
    ranked = sorted(
        (
            (-_STATUS_RANK[fix["status"]], -check["weight"], order, index, check["name"], fix)
            for order, check in enumerate(checks)
            for index, fix in enumerate(check["fixes"])
        ),
        key=lambda item: item[:4],
    )
    fixes = _unique([{"check": name, **fix} for *_, name, fix in ranked])
    return fixes[:MAX_TOP_FIXES]
