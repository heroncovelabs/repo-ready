"""Single-command onboarding bundle: every readiness artifact in one directory.

:func:`build_onboarding_bundle` inspects a repository with the existing
audits and returns the content of each bundle file; :func:`write_onboarding_bundle`
writes them into an output directory.  The bundle holds:

- ``readiness_report.json``: the :func:`~repo_ready.unified_audit.run_full_repo_audit`
  report plus the onboarding brief
- ``ORMAS_READY.md``: the onboarding brief from
  :mod:`repo_ready.ormas_onboarding_brief`
- ``readiness_badge.svg``: the SVG badge for the rounded readiness score
- ``autofix.patch``: the ``git apply``-ready patch from
  :mod:`repo_ready.pr_autofix_patcher` (empty when nothing needs fixing)
- ``scorecard.html``: the HTML scorecard, with each issue listing the fixes
  of its check

The repository itself is only read.  Only the standard library is used and
the same tree always yields byte-identical files.  Run it as
``python -m repo_ready.e2e_onboarding_pipeline ROOT --output-dir DIR``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .badge_svg import render_readiness_badge
from .html_report import render_repo_ready_html
from .ormas_onboarding_brief import BRIEF_FILENAME, build_brief, render_brief
from .pr_autofix_patcher import build_autofix_patch
from .unified_audit import run_full_repo_audit

__all__ = [
    "BADGE_FILENAME",
    "BUNDLE_FILENAMES",
    "HTML_FILENAME",
    "PATCH_FILENAME",
    "REPORT_FILENAME",
    "build_onboarding_bundle",
    "main",
    "write_onboarding_bundle",
]

REPORT_FILENAME = "readiness_report.json"
BADGE_FILENAME = "readiness_badge.svg"
PATCH_FILENAME = "autofix.patch"
HTML_FILENAME = "scorecard.html"
BUNDLE_FILENAMES: tuple[str, ...] = (
    REPORT_FILENAME,
    BRIEF_FILENAME,
    BADGE_FILENAME,
    PATCH_FILENAME,
    HTML_FILENAME,
)


def build_onboarding_bundle(
    root: str | os.PathLike[str], *, visibility: str = "public", graded: bool = False
) -> dict[str, str]:
    """Return the bundle for ``root`` as ``{filename: content}`` in :data:`BUNDLE_FILENAMES` order.

    ``visibility`` and ``graded`` are passed to
    :func:`~repo_ready.ormas_onboarding_brief.build_brief`.  Raises
    ``NotADirectoryError`` when ``root`` is not a directory and ``ValueError``
    for an unknown ``visibility``.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    brief = build_brief(root_path, visibility=visibility, graded=graded)
    report = run_full_repo_audit(root_path)
    patch = build_autofix_patch(root_path)["patch"]
    repo_name = root_path.resolve().name

    return {
        REPORT_FILENAME: json.dumps({**report, "brief": brief}, indent=2, sort_keys=True) + "\n",
        BRIEF_FILENAME: render_brief(brief),
        BADGE_FILENAME: render_readiness_badge(_badge_score(report["score"])),
        PATCH_FILENAME: patch,
        HTML_FILENAME: render_repo_ready_html(_html_report(report), repo_name=repo_name),
    }


def write_onboarding_bundle(
    root: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    visibility: str = "public",
    graded: bool = False,
) -> list[Path]:
    """Build the bundle for ``root`` and write it into ``output_dir``.

    ``output_dir`` (and missing parents) is created when needed and existing
    bundle files are overwritten.  Returns the written paths in
    :data:`BUNDLE_FILENAMES` order.
    """
    bundle = build_onboarding_bundle(root, visibility=visibility, graded=graded)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in bundle.items():
        path = out / name
        # newline="" keeps CRLF lines in the patch byte-exact on every platform.
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m repo_ready.e2e_onboarding_pipeline",
        description="Write the repo-ready onboarding bundle for a repository.",
    )
    parser.add_argument("root", nargs="?", default=".", help="repository root (default: .)")
    parser.add_argument("-o", "--output-dir", default="repo-ready-bundle", help="output directory")
    parser.add_argument("--visibility", choices=("public", "private"), default="public")
    parser.add_argument("--graded", action="store_true", help="onboard as a Graded job")
    args = parser.parse_args(argv)
    try:
        paths = write_onboarding_bundle(
            args.root, args.output_dir, visibility=args.visibility, graded=args.graded
        )
    except OSError as exc:
        parser.exit(2, f"error: {exc}\n")
    for path in paths:
        print(path)
    return 0


def _badge_score(score: float) -> int:
    # Round half up; the badge needs an integer between 0 and 100.
    return min(100, max(0, int(score + 0.5)))


def _html_report(report: dict[str, Any]) -> dict[str, Any]:
    fixes_by_check = {
        check["name"]: [fix["message"] for fix in check["fixes"] if fix["status"] != "pass"]
        for check in report["checks"]
    }
    scorecard = report["scorecard"]
    issues = [
        {**issue, "fix": fixes_by_check.get(issue["name"], [])} for issue in scorecard["issues"]
    ]
    return {**scorecard, "issues": issues}


if __name__ == "__main__":
    raise SystemExit(main())
