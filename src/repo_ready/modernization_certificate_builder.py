"""Assemble a tamper-evident Modernization Outcome Certificate.

``build_modernization_certificate`` condenses a campaign mapping and a sequence
of delivery mappings into a JSON-friendly certificate dict::

    {
        "schema_version": "1",
        "campaign": "Q3 modernization",
        "generated_from": "campaign+deliveries",
        "contracts": [
            {
                "id": "C-1",
                "repo": "acme/api",
                "title": "upgrade runtime",
                "grade": "graded",
                "status": "completed",
                "receipt_id": "rcpt-1",
                "checks": [{"name": "pytest", "status": "passed"}, ...],
                "checks_passed": 2,
                "checks_failed": 0,
                "merged_without_repair": True,
            },
            ...
        ],
        "totals": {
            "contracts": 1,
            "completed": 1,
            "graded": 1,
            "checks": 2,
            "checks_passed": 2,
            "checks_failed": 0,
            "merged_without_repair": 1,
        },
        "all_merged_without_repair": True,
        "digest": "<64 hex chars>",
    }

Only completed *graded* contracts are certified; every other delivery is
ignored.  Contracts are sorted by ``(id, repo, title)`` and their checks by
``(name, status)`` so the same inputs always produce the same certificate.

The ``digest`` is the SHA-256 of the canonical JSON encoding of the certificate
without its ``digest`` key (sorted keys, compact separators, ASCII only), so any
edit to a certified field changes the digest.  :func:`verify_certificate_digest`
recomputes it.

No model or provider names are ever recorded: any ``model``/``provider`` style
key in the inputs is dropped, and free text is scrubbed of known vendor names
before it reaches the certificate.  :func:`render_certificate_html` renders the
certificate as a single self-contained HTML page with every value escaped and
no external resources.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

SCHEMA_VERSION = "1"
GRADED = "graded"
COMPLETED = "completed"
PASSED = "passed"
FAILED = "failed"
CHECK_STATUSES = (PASSED, FAILED)

#: Keys that would identify a model or provider; they never reach the output.
FORBIDDEN_KEYS = frozenset(
    {
        "model",
        "models",
        "model_name",
        "model_id",
        "provider",
        "providers",
        "provider_name",
        "vendor",
        "llm",
        "llm_model",
        "agent",
        "agent_name",
    }
)

#: Vendor names scrubbed from free text, longest first so prefixes match fully.
VENDOR_NAMES = (
    "openai",
    "anthropic",
    "google",
    "gemini",
    "mistral",
    "cohere",
    "llama",
    "claude",
    "gpt-4",
    "gpt-3",
    "gpt",
    "azure",
    "bedrock",
    "vertex",
    "ollama",
    "deepseek",
    "qwen",
    "copilot",
    "chatgpt",
)
REDACTED = "[redacted]"

_VENDOR_RE = re.compile(
    r"(?<![0-9a-z])(?:" + "|".join(re.escape(name) for name in VENDOR_NAMES) + r")(?![0-9a-z])",
    re.IGNORECASE,
)
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")

_CSS = """\
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;\
color:#212121;background:#f5f5f5;line-height:1.5}
main{max-width:72rem;margin:0 auto;padding:1.5rem}
h1{margin:0 0 .25rem;font-size:1.6rem;word-break:break-word}
h2{font-size:1.2rem;margin:2rem 0 .75rem}
.summary{margin:0 0 1rem;color:#555}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(11rem,1fr));gap:1rem}
.tile{background:#fff;border-radius:.5rem;padding:1rem 1.25rem;\
box-shadow:0 1px 3px rgba(0,0,0,.12)}
.tile .label{display:block;font-size:.8rem;text-transform:uppercase;\
letter-spacing:.04em;color:#616161}
.tile .value{display:block;font-size:1.8rem;font-weight:700;\
font-variant-numeric:tabular-nums}
.tile .note{display:block;font-size:.8rem;color:#757575}
table{width:100%;border-collapse:collapse;background:#fff;border-radius:.5rem;\
box-shadow:0 1px 3px rgba(0,0,0,.12)}
th,td{padding:.5rem .75rem;border-bottom:1px solid #eee;text-align:left;\
word-break:break-word}
th{font-size:.8rem;text-transform:uppercase;letter-spacing:.04em;color:#616161}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.85rem;\
word-break:break-all}
.good{color:#2e7d32}
.bad{color:#c62828}
.muted{color:#757575}
.digest{background:#fff;border-radius:.5rem;padding:.75rem 1rem;\
box-shadow:0 1px 3px rgba(0,0,0,.12)}
"""


def build_modernization_certificate(
    campaign: Mapping[str, Any],
    deliveries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build a certificate dict from ``campaign`` and ``deliveries``.

    ``campaign`` supplies an optional ``name``/``campaign`` label and an
    optional ``deliveries``/``contracts`` sequence used when ``deliveries`` is
    empty.  Each delivery is certified only when its ``status`` is
    ``completed`` and its ``grade`` is ``graded`` (case-insensitive); all other
    entries are skipped.  Non-mapping entries are skipped as well.

    Raises ``TypeError`` when ``campaign`` is not a mapping or ``deliveries``
    is not a sequence of mappings.
    """
    if not isinstance(campaign, Mapping):
        raise TypeError("campaign must be a mapping")
    if isinstance(deliveries, (str, bytes)) or not isinstance(deliveries, Sequence):
        raise TypeError("deliveries must be a sequence of mappings")

    items: list[Mapping[str, Any]] = list(deliveries)
    if not items:
        items = _mappings(campaign.get("deliveries") or campaign.get("contracts"))

    contracts = [
        entry for entry in (_contract(item) for item in items if isinstance(item, Mapping))
        if entry is not None
    ]
    contracts.sort(key=lambda entry: (entry["id"], entry["repo"], entry["title"]))

    checks = sum(len(entry["checks"]) for entry in contracts)
    checks_passed = sum(entry["checks_passed"] for entry in contracts)
    merged = sum(1 for entry in contracts if entry["merged_without_repair"])
    totals = {
        "contracts": len(contracts),
        "completed": len(contracts),
        "graded": len(contracts),
        "checks": checks,
        "checks_passed": checks_passed,
        "checks_failed": checks - checks_passed,
        "merged_without_repair": merged,
    }
    certificate: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "campaign": _text(campaign.get("name") or campaign.get("campaign")),
        "generated_from": "campaign+deliveries",
        "contracts": contracts,
        "totals": totals,
        "all_merged_without_repair": bool(contracts) and merged == len(contracts),
    }
    certificate["digest"] = certificate_digest(certificate)
    return certificate


def certificate_digest(certificate: Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 digest of ``certificate``.

    The ``digest`` key itself is excluded, so the digest can be recomputed from
    a certificate that already carries one.  Raises ``TypeError`` when
    ``certificate`` is not a mapping.
    """
    if not isinstance(certificate, Mapping):
        raise TypeError("certificate must be a mapping")
    payload = {key: value for key, value in certificate.items() if key != "digest"}
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_certificate_digest(certificate: Mapping[str, Any]) -> bool:
    """True when ``certificate`` carries a well-formed, matching digest."""
    if not isinstance(certificate, Mapping):
        raise TypeError("certificate must be a mapping")
    digest = certificate.get("digest")
    if not isinstance(digest, str) or not _DIGEST_RE.match(digest):
        return False
    return digest == certificate_digest(certificate)


def render_certificate_html(cert: Mapping[str, Any]) -> str:
    """Render ``cert`` as a self-contained, fully escaped HTML page.

    Missing or malformed sections render as empty rather than failing, so a
    partially filled certificate still produces a readable page.  Raises
    ``TypeError`` when ``cert`` is not a mapping.
    """
    if not isinstance(cert, Mapping):
        raise TypeError("cert must be a mapping")

    campaign = _text(cert.get("campaign"))
    heading = _esc(campaign or "Modernization outcome certificate")
    contracts = [entry for entry in _as_list(cert.get("contracts")) if isinstance(entry, Mapping)]
    totals = _as_mapping(cert.get("totals"))
    digest = _text(cert.get("digest"))
    verified = verify_certificate_digest(cert)

    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{heading}</title>",
        f"<style>\n{_CSS}</style>",
        "</head>",
        "<body>",
        "<main>",
        f"<h1>{heading}</h1>",
        f'<p class="summary">Modernization outcome certificate - '
        f"{_count(totals.get('contracts', len(contracts)))} certified "
        f"{'contract' if _count(totals.get('contracts', len(contracts))) == 1 else 'contracts'}"
        "</p>",
        '<section class="tiles">',
        _tile("Certified contracts", str(_count(totals.get("contracts", len(contracts))))),
        _tile(
            "Deterministic checks",
            str(_count(totals.get("checks"))),
            f"{_count(totals.get('checks_passed'))} passed, "
            f"{_count(totals.get('checks_failed'))} failed",
        ),
        _tile(
            "Merged without repair",
            str(_count(totals.get("merged_without_repair"))),
            "all certified contracts" if cert.get("all_merged_without_repair") else "partial",
            "good" if cert.get("all_merged_without_repair") else "bad",
        ),
        "</section>",
        "<h2>Certified contracts</h2>",
        *_contract_table(contracts),
        "<h2>Certificate digest</h2>",
        '<p class="digest">SHA-256 <code>' + _esc(digest or "unavailable") + "</code>"
        + (
            ' <span class="good">verified</span>'
            if verified
            else ' <span class="bad">unverified</span>'
        )
        + "</p>",
        "</main>",
        "</body>",
        "</html>",
    ]
    return "\n".join(parts) + "\n"


def _contract(item: Mapping[str, Any]) -> dict[str, Any] | None:
    """Normalize one delivery into a certificate contract, or ``None``."""
    if _text(item.get("status")).lower() != COMPLETED:
        return None
    if _text(item.get("grade")).lower() != GRADED:
        return None

    checks = [_check(check) for check in _mappings(item.get("checks"))]
    checks = [check for check in checks if check is not None]
    checks.sort(key=lambda check: (check["name"], check["status"]))
    passed = sum(1 for check in checks if check["status"] == PASSED)

    return {
        "id": _text(item.get("id") or item.get("contract_id")) or "unlabelled contract",
        "repo": _text(item.get("repo")),
        "title": _text(item.get("title")),
        "grade": GRADED,
        "status": COMPLETED,
        "receipt_id": _text(item.get("receipt_id") or item.get("receipt")),
        "checks": checks,
        "checks_passed": passed,
        "checks_failed": len(checks) - passed,
        "merged_without_repair": _flag(
            item.get("merged_without_repair", item.get("merged_clean"))
        ),
    }


def _check(item: Mapping[str, Any]) -> dict[str, str] | None:
    """Normalize one deterministic check; unknown statuses are dropped."""
    name = _text(item.get("name") or item.get("check"))
    status = _text(item.get("status")).lower()
    if not name or status not in CHECK_STATUSES:
        return None
    return {"name": name, "status": status}


def _tile(label: str, value: str, note: str = "", css_class: str = "") -> str:
    value_class = f' class="value {css_class}"' if css_class else ' class="value"'
    note_html = f'<span class="note">{_esc(note)}</span>' if note else ""
    return (
        '<div class="tile">'
        f'<span class="label">{_esc(label)}</span>'
        f"<span{value_class}>{_esc(value)}</span>"
        f"{note_html}"
        "</div>"
    )


def _contract_table(contracts: list[Mapping[str, Any]]) -> list[str]:
    if not contracts:
        return ['<p class="muted">No completed graded contracts were certified.</p>']
    lines = [
        "<table>",
        "<thead>",
        "<tr>"
        '<th scope="col">Contract</th>'
        '<th scope="col">Repository</th>'
        '<th scope="col">Receipt</th>'
        '<th scope="col">Checks</th>'
        '<th scope="col">Merged without repair</th>'
        "</tr>",
        "</thead>",
        "<tbody>",
    ]
    for entry in contracts:
        checks = _as_list(entry.get("checks"))
        passed = _count(entry.get("checks_passed"))
        failed = _count(entry.get("checks_failed"))
        label = _text(entry.get("title")) or _text(entry.get("id"))
        merged = bool(entry.get("merged_without_repair"))
        lines.append(
            "<tr>"
            f"<td>{_esc(_text(entry.get('id')))}"
            + (f"<br><span class=\"muted\">{_esc(label)}</span>" if label else "")
            + "</td>"
            f"<td>{_esc(_text(entry.get('repo'))) or '<span class=\"muted\">-</span>'}</td>"
            f"<td><code>{_esc(_text(entry.get('receipt_id')) or '-')}</code></td>"
            f'<td class="{_check_class(passed, failed)}">{passed} passed'
            + (f", {failed} failed" if failed else "")
            + f" of {len(checks)}</td>"
            f'<td class="{"good" if merged else "bad"}">'
            f"{'yes' if merged else 'no'}</td>"
            "</tr>"
        )
    lines += ["</tbody>", "</table>"]
    return lines


def _check_class(passed: int, failed: int) -> str:
    if failed:
        return "bad"
    return "good" if passed else "muted"


def _mappings(items: object) -> list[Mapping[str, Any]]:
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        return []
    return [item for item in items if isinstance(item, Mapping)]


def _as_list(value: object) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _as_mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def _flag(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return False


def _text(value: object) -> str:
    """Return ``value`` as scrubbed, stripped text (``""`` for non-strings)."""
    if not isinstance(value, str):
        return ""
    return _VENDOR_RE.sub(REDACTED, value).strip()


def _esc(text: str) -> str:
    return html.escape(text, quote=True)
