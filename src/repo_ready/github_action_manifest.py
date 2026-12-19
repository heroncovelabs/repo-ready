"""Render and validate the ``action.yml`` published as ``heroncovelabs/repo-ready``.

``default_manifest`` describes the repo-ready composite action: it sets up
Python, installs repo-ready from the action's own checkout and runs
``repo-ready check``, exposing the exit code as the ``exit-code`` output.
``render_action_yml`` turns a manifest into deterministic YAML and
``marketplace_metadata`` derives the GitHub Marketplace listing for a release.

``validate_manifest`` reports every problem that would break the action or its
Marketplace listing: missing branding, descriptions over the Marketplace limit,
malformed input/output ids, unpinned ``uses`` references and ``${{ }}``
expressions inside ``run`` scripts (a script-injection risk; pass values via
``env`` instead).  ``audit_action_yml`` checks the top-level keys of an existing
``action.yml`` text.  Only the Python standard library is used.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

__all__ = [
    "ACTION_PATH",
    "ACTION_REPOSITORY",
    "BRANDING_COLORS",
    "MAX_DESCRIPTION_LENGTH",
    "SHELLS",
    "ActionInput",
    "ActionManifest",
    "ActionManifestError",
    "ActionOutput",
    "ActionStep",
    "audit_action_yml",
    "default_manifest",
    "marketplace_metadata",
    "render_action_yml",
    "validate_manifest",
]

ACTION_REPOSITORY = "heroncovelabs/repo-ready"
ACTION_PATH = "action.yml"
SETUP_PYTHON = "actions/setup-python@v5.6.0"

# Colors accepted by ``branding.color`` in action metadata.
BRANDING_COLORS = (
    "white",
    "yellow",
    "blue",
    "green",
    "orange",
    "red",
    "purple",
    "gray-dark",
    "black",
)
# GitHub Marketplace truncates and rejects longer action descriptions.
MAX_DESCRIPTION_LENGTH = 125

# Built-in shells a composite ``run`` step may name.
SHELLS = ("bash", "sh", "pwsh", "powershell", "python", "cmd")

REQUIRED_KEYS = ("name", "description", "runs")
KNOWN_KEYS = ("name", "author", "description", "inputs", "outputs", "runs", "branding")

_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_ICON_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_USES_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[A-Za-z0-9_.-]+$")
_SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_TOP_LEVEL_KEY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)\s*:")

_CHECK_SCRIPT = """\
set +e
repo-ready check "$INPUT_PATH" --format "$INPUT_FORMAT"
code=$?
echo "exit-code=$code" >> "$GITHUB_OUTPUT"
exit "$code"
"""


class ActionManifestError(ValueError):
    """Raised when a manifest cannot be rendered or published."""


@dataclass(frozen=True)
class ActionInput:
    id: str
    description: str
    default: str | None = None
    required: bool = False


@dataclass(frozen=True)
class ActionOutput:
    id: str
    description: str
    value: str


@dataclass(frozen=True)
class ActionStep:
    """One composite step: exactly one of ``uses`` or ``run`` must be set."""

    name: str
    uses: str | None = None
    run: str | None = None
    shell: str | None = None
    id: str | None = None
    with_: tuple[tuple[str, str], ...] = ()
    env: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ActionManifest:
    name: str
    description: str
    author: str
    icon: str
    color: str
    inputs: tuple[ActionInput, ...] = ()
    outputs: tuple[ActionOutput, ...] = ()
    steps: tuple[ActionStep, ...] = ()


def default_manifest() -> ActionManifest:
    """Return the manifest for the ``heroncovelabs/repo-ready`` composite action."""
    return ActionManifest(
        name="repo-ready check",
        description="Check test reproducibility and task readiness of a repository.",
        author="heroncovelabs",
        icon="check-circle",
        color="green",
        inputs=(
            ActionInput("path", "Repository root to check.", default="."),
            ActionInput(
                "format",
                "Report format: text, markdown, json, sarif or pr-comment.",
                default="text",
            ),
            ActionInput("python-version", "Python version used to run repo-ready.", default="3.12"),
        ),
        outputs=(
            ActionOutput(
                "exit-code",
                "Exit code of repo-ready check.",
                "${{ steps.check.outputs.exit-code }}",
            ),
        ),
        steps=(
            ActionStep(
                "Set up Python",
                uses=SETUP_PYTHON,
                with_=(("python-version", "${{ inputs.python-version }}"),),
            ),
            ActionStep(
                "Install repo-ready",
                run='python -m pip install "$GITHUB_ACTION_PATH"\n',
                shell="bash",
            ),
            ActionStep(
                "Run repo-ready check",
                id="check",
                run=_CHECK_SCRIPT,
                shell="bash",
                env=(
                    ("INPUT_PATH", "${{ inputs.path }}"),
                    ("INPUT_FORMAT", "${{ inputs.format }}"),
                ),
            ),
        ),
    )


def validate_manifest(manifest: ActionManifest) -> tuple[str, ...]:
    """Return every problem with ``manifest``; an empty tuple means it is publishable."""
    problems: list[str] = []
    for label, value in (
        ("name", manifest.name),
        ("description", manifest.description),
        ("author", manifest.author),
    ):
        problems += _text_problems(label, value)
    if len(manifest.description) > MAX_DESCRIPTION_LENGTH:
        problems.append(
            f"description is {len(manifest.description)} characters; "
            f"the Marketplace allows at most {MAX_DESCRIPTION_LENGTH}"
        )
    if not _ICON_RE.match(manifest.icon):
        problems.append(f"branding icon must be a Feather icon name: {manifest.icon!r}")
    if manifest.color not in BRANDING_COLORS:
        problems.append(f"branding color must be one of {list(BRANDING_COLORS)}: {manifest.color!r}")

    problems += _duplicate_problems("input", [item.id for item in manifest.inputs])
    for item in manifest.inputs:
        problems += _id_problems("input", item.id)
        problems += _text_problems(f"input {item.id!r} description", item.description)
        if item.default is not None:
            problems += _text_problems(f"input {item.id!r} default", item.default, allow_empty=True)

    problems += _duplicate_problems("output", [item.id for item in manifest.outputs])
    for item in manifest.outputs:
        problems += _id_problems("output", item.id)
        problems += _text_problems(f"output {item.id!r} description", item.description)
        problems += _text_problems(f"output {item.id!r} value", item.value)

    if not manifest.steps:
        problems.append("runs.steps must contain at least one step")
    problems += _duplicate_problems("step", [step.id for step in manifest.steps if step.id])
    for index, step in enumerate(manifest.steps, start=1):
        problems += _step_problems(index, step)
    return tuple(problems)


def render_action_yml(manifest: ActionManifest) -> str:
    """Render ``manifest`` as ``action.yml`` text; raise if it is invalid."""
    _ensure_valid(manifest)
    lines = [
        f"name: {_quote(manifest.name)}",
        f"author: {_quote(manifest.author)}",
        f"description: {_quote(manifest.description)}",
    ]
    if manifest.inputs:
        lines.append("inputs:")
        for item in manifest.inputs:
            lines += [
                f"  {item.id}:",
                f"    description: {_quote(item.description)}",
                f"    required: {'true' if item.required else 'false'}",
            ]
            if item.default is not None:
                lines.append(f"    default: {_quote(item.default)}")
    if manifest.outputs:
        lines.append("outputs:")
        for item in manifest.outputs:
            lines += [
                f"  {item.id}:",
                f"    description: {_quote(item.description)}",
                f"    value: {_quote(item.value)}",
            ]
    lines += ["runs:", "  using: composite", "  steps:"]
    for step in manifest.steps:
        lines += _render_step(step)
    lines += ["branding:", f"  icon: {_quote(manifest.icon)}", f"  color: {_quote(manifest.color)}"]
    return "\n".join(lines) + "\n"


def marketplace_metadata(manifest: ActionManifest, version: str) -> dict[str, object]:
    """Return the Marketplace listing for releasing ``manifest`` as ``v{version}``."""
    _ensure_valid(manifest)
    if not _SEMVER_RE.match(version):
        raise ActionManifestError(f"version must be MAJOR.MINOR.PATCH: {version!r}")
    major = version.split(".", 1)[0]
    slug = re.sub(r"[^a-z0-9]+", "-", manifest.name.lower()).strip("-")
    if not slug:
        raise ActionManifestError(f"name has no letters or digits: {manifest.name!r}")
    return {
        "repository": ACTION_REPOSITORY,
        "name": manifest.name,
        "description": manifest.description,
        "author": manifest.author,
        "branding": {"icon": manifest.icon, "color": manifest.color},
        "release_tag": f"v{version}",
        "major_tag": f"v{major}",
        "uses": f"{ACTION_REPOSITORY}@v{major}",
        "marketplace_url": f"https://github.com/marketplace/actions/{slug}",
    }


def audit_action_yml(text: str) -> tuple[str, ...]:
    """Check the top-level keys of an ``action.yml`` text.

    Reports missing required keys, missing ``branding`` (required by the
    Marketplace), unknown keys and keys defined more than once.
    """
    keys: list[str] = []
    for line in text.splitlines():
        match = _TOP_LEVEL_KEY_RE.match(line)
        if match:
            keys.append(match.group(1))
    problems = [f"missing required key {key!r}" for key in REQUIRED_KEYS if key not in keys]
    if "branding" not in keys:
        problems.append("missing 'branding' (required for a Marketplace listing)")
    problems += [f"unknown top-level key {key!r}" for key in keys if key not in KNOWN_KEYS]
    problems += _duplicate_problems("top-level key", keys)
    return tuple(problems)


def _ensure_valid(manifest: ActionManifest) -> None:
    problems = validate_manifest(manifest)
    if problems:
        raise ActionManifestError("; ".join(problems))


def _text_problems(label: str, value: str, *, allow_empty: bool = False) -> list[str]:
    if not allow_empty and not value.strip():
        return [f"{label} must not be empty"]
    if _CONTROL_RE.search(value):
        return [f"{label} must be a single line without control characters"]
    return []


def _id_problems(kind: str, ident: str) -> list[str]:
    if _ID_RE.match(ident):
        return []
    return [f"{kind} id must start with a letter or '_' and contain only [A-Za-z0-9_-]: {ident!r}"]


def _duplicate_problems(kind: str, idents: list[str]) -> list[str]:
    seen: set[str] = set()
    problems = []
    for ident in idents:
        key = ident.lower()
        if key in seen:
            problems.append(f"duplicate {kind} {ident!r}")
        seen.add(key)
    return problems


def _step_problems(index: int, step: ActionStep) -> list[str]:
    label = f"step {index}"
    problems = _text_problems(f"{label} name", step.name)
    if step.id is not None:
        problems += _id_problems(label, step.id)
    if (step.uses is None) == (step.run is None):
        problems.append(f"{label} must set exactly one of 'uses' or 'run'")
    if step.uses is not None and not _USES_RE.match(step.uses):
        problems.append(f"{label} 'uses' must be pinned as owner/repo@ref: {step.uses!r}")
    if step.run is not None:
        if not step.run.strip():
            problems.append(f"{label} 'run' must not be empty")
        elif step.run[0].isspace():
            problems.append(f"{label} 'run' must not start with whitespace")
        if "${{" in step.run:
            problems.append(f"{label} 'run' must not contain '${{{{' expressions; pass them via env")
        if step.shell not in SHELLS:
            problems.append(f"{label} 'run' requires 'shell' to be one of {list(SHELLS)}")
    elif step.shell is not None:
        problems.append(f"{label} 'shell' is only valid with 'run'")
    for kind, pairs in (("with", step.with_), ("env", step.env)):
        problems += _duplicate_problems(f"{label} {kind} key", [key for key, _ in pairs])
        for key, value in pairs:
            problems += _id_problems(f"{label} {kind}", key)
            problems += _text_problems(f"{label} {kind} {key!r}", value, allow_empty=True)
    return problems


def _render_step(step: ActionStep) -> list[str]:
    lines = [f"    - name: {_quote(step.name)}"]
    if step.id is not None:
        lines.append(f"      id: {step.id}")
    if step.uses is not None:
        lines.append(f"      uses: {step.uses}")
    for kind, pairs in (("with", step.with_), ("env", step.env)):
        if pairs:
            lines.append(f"      {kind}:")
            lines += [f"        {key}: {_quote(value)}" for key, value in pairs]
    if step.shell is not None:
        lines.append(f"      shell: {step.shell}")
    if step.run is not None:
        lines.append("      run: |")
        lines += [f"        {line}" if line else "" for line in step.run.splitlines()]
    return lines


def _quote(value: str) -> str:
    # JSON strings are valid YAML double-quoted scalars, so nothing can inject YAML.
    return json.dumps(value, ensure_ascii=False)
