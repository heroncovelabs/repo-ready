"""Deterministic clustering of verifier failure outputs for Graded jobs.

When a Graded job's verifier fails, against a public repo or a private repo,
its output is captured as a trace. ``cluster_failure_traces`` assigns every
trace to one bucket and groups traces with the same normalised signature:

- ``scope_violation``: the change touched paths outside the allowed scope;
- ``timeout``: the run hit a time limit (output, ``timed_out`` or exit 124);
- ``setup``: the environment, collection or fixtures failed before tests ran;
- ``assertion``: tests ran and an assertion failed;
- ``unclassified``: nothing recognisable was found.

When several buckets match, the first one in the list above wins: a scope
violation is a contract breach whatever else happened, a timeout truncates
the output that follows, and setup failures cascade into later assertions.

Signatures replace volatile details (numbers, hex addresses, temporary paths,
quoted values) so that the same failure clusters together across runs. Every
result is sorted, so identical input always yields identical output.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

SCOPE_VIOLATION = "scope_violation"
TIMEOUT = "timeout"
SETUP = "setup"
ASSERTION = "assertion"
UNCLASSIFIED = "unclassified"

BUCKETS: tuple[str, ...] = (SCOPE_VIOLATION, TIMEOUT, SETUP, ASSERTION, UNCLASSIFIED)

TIMEOUT_EXIT_CODE = 124
MAX_SIGNATURE_CHARS = 200
SIGNED_BY = "The Ormas team"

# Ordered by priority: the first bucket with a matching line wins.
BUCKET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        SCOPE_VIOLATION,
        re.compile(
            r"\bscope[ _-]?violation\b|\boutside (?:the )?allowed (?:paths|scope)\b"
            r"|\b(?:immutable|disallowed|forbidden|protected) (?:path|file)s?\b",
            re.IGNORECASE,
        ),
    ),
    (
        TIMEOUT,
        re.compile(
            r"\bTimeoutError\b|\btimed out\b|\bdeadline exceeded\b|\bTimeoutExpired\b"
            r"|\btime limit exceeded\b",
            re.IGNORECASE,
        ),
    ),
    (
        SETUP,
        re.compile(
            r"\bModuleNotFoundError\b|\bImportError\b|\bNo module named\b"
            r"|\berrors? during collection\b|\bERROR at setup\b|\bfixture '[^']+' not found\b"
            r"|\bcommand not found\b|\bNo such file or directory\b"
            r"|\bSyntaxError\b|\bIndentationError\b",
        ),
    ),
    (
        ASSERTION,
        re.compile(r"\bAssertionError\b|^E\s+assert\b|^\s*assert\b|\bexpected\b.*\bgot\b"),
    ),
)

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
HEX_ADDRESS_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
TMP_PATH_RE = re.compile(r"(?:/tmp|/var/folders)/\S*")
QUOTED_RE = re.compile(r"'[^']*'|\"[^\"]*\"")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class FailureTrace:
    """One failed verifier run.

    ``trace_id`` must be a non-empty string, unique within a clustering call.
    ``exit_code`` is the process exit status when known, and ``timed_out``
    is set when the harness itself enforced a time limit.
    """

    trace_id: str
    output: str
    exit_code: int | None = None
    timed_out: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.trace_id, str) or not self.trace_id.strip():
            raise ValueError("trace_id must be a non-empty string")
        if not isinstance(self.output, str):
            raise TypeError(f"output of trace {self.trace_id!r} must be a string")
        if self.exit_code is not None and (
            isinstance(self.exit_code, bool) or not isinstance(self.exit_code, int)
        ):
            raise TypeError(f"exit_code of trace {self.trace_id!r} must be an int or None")
        if not isinstance(self.timed_out, bool):
            raise TypeError(f"timed_out of trace {self.trace_id!r} must be a bool")


@dataclass(frozen=True)
class TraceClassification:
    """Bucket of one trace and the normalised signature it clusters on."""

    trace_id: str
    bucket: str
    signature: str


@dataclass(frozen=True)
class FailureCluster:
    """Traces that share a bucket and a signature, with ids sorted."""

    cluster_id: str
    bucket: str
    signature: str
    trace_ids: tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.trace_ids)

    def to_dict(self) -> dict[str, object]:
        return {
            "cluster_id": self.cluster_id,
            "bucket": self.bucket,
            "signature": self.signature,
            "size": self.size,
            "trace_ids": list(self.trace_ids),
        }


@dataclass(frozen=True)
class ClusterReport:
    """All clusters, ordered by bucket priority, then size, then signature."""

    clusters: tuple[FailureCluster, ...]

    @property
    def bucket_counts(self) -> dict[str, int]:
        """Number of traces per bucket, with every bucket present."""
        counts = dict.fromkeys(BUCKETS, 0)
        for cluster in self.clusters:
            counts[cluster.bucket] += cluster.size
        return counts

    @property
    def total_traces(self) -> int:
        return sum(cluster.size for cluster in self.clusters)

    def to_dict(self) -> dict[str, object]:
        return {
            "total_traces": self.total_traces,
            "bucket_counts": self.bucket_counts,
            "clusters": [cluster.to_dict() for cluster in self.clusters],
        }

    def render_markdown(self) -> str:
        """Render a summary suitable for a Graded job comment."""
        lines = [
            "## Graded verifier failure clusters",
            "",
            f"{self.total_traces} failed trace(s) in {len(self.clusters)} cluster(s).",
            "",
            "| Bucket | Traces |",
            "| --- | --- |",
        ]
        lines.extend(f"| {bucket} | {count} |" for bucket, count in self.bucket_counts.items())
        for cluster in self.clusters:
            signature = cluster.signature.replace("`", "'") or "(no signature)"
            lines.extend(
                [
                    "",
                    f"### `{cluster.cluster_id}` {cluster.bucket} ({cluster.size})",
                    "",
                    f"Signature: `{signature}`",
                    "",
                    "Traces: " + ", ".join(f"`{trace_id}`" for trace_id in cluster.trace_ids),
                ]
            )
        lines.extend(["", f"— {SIGNED_BY}", ""])
        return "\n".join(lines)


def normalize_line(line: str) -> str:
    """Strip ANSI codes and replace volatile details with placeholders."""
    text = ANSI_RE.sub("", line)
    text = HEX_ADDRESS_RE.sub("<hex>", text)
    text = TMP_PATH_RE.sub("<tmp>", text)
    text = QUOTED_RE.sub("<str>", text)
    text = NUMBER_RE.sub("<n>", text)
    return WHITESPACE_RE.sub(" ", text).strip()[:MAX_SIGNATURE_CHARS]


def classify_trace(trace: FailureTrace) -> TraceClassification:
    """Assign ``trace`` to the highest-priority bucket that matches it.

    The signature is the first matching line for that bucket, normalised. A
    timeout signalled only by ``timed_out`` or exit code 124 uses the
    signature ``timed out``; unclassified traces use their last non-empty line.
    """
    lines = [ANSI_RE.sub("", line) for line in trace.output.splitlines()]
    for bucket, pattern in BUCKET_PATTERNS:
        for line in lines:
            if pattern.search(line):
                return TraceClassification(trace.trace_id, bucket, normalize_line(line))
        if bucket == TIMEOUT and (trace.timed_out or trace.exit_code == TIMEOUT_EXIT_CODE):
            return TraceClassification(trace.trace_id, TIMEOUT, "timed out")
    non_empty = [line for line in lines if line.strip()]
    signature = normalize_line(non_empty[-1]) if non_empty else ""
    return TraceClassification(trace.trace_id, UNCLASSIFIED, signature)


def cluster_id_for(bucket: str, signature: str) -> str:
    """Stable 12-character id for a bucket and signature pair."""
    digest = hashlib.sha256(f"{bucket}\n{signature}".encode()).hexdigest()
    return digest[:12]


def cluster_failure_traces(traces: Iterable[FailureTrace]) -> ClusterReport:
    """Classify ``traces`` and group them by bucket and signature.

    Raises ``TypeError`` for items that are not :class:`FailureTrace` and
    ``ValueError`` for duplicate trace ids. Input order does not matter.
    """
    groups: dict[tuple[str, str], list[str]] = {}
    seen: set[str] = set()
    for trace in traces:
        if not isinstance(trace, FailureTrace):
            raise TypeError(f"expected FailureTrace, got {type(trace).__name__}")
        if trace.trace_id in seen:
            raise ValueError(f"duplicate trace_id {trace.trace_id!r}")
        seen.add(trace.trace_id)
        result = classify_trace(trace)
        groups.setdefault((result.bucket, result.signature), []).append(trace.trace_id)

    clusters = [
        FailureCluster(cluster_id_for(bucket, signature), bucket, signature, tuple(sorted(ids)))
        for (bucket, signature), ids in groups.items()
    ]
    clusters.sort(key=lambda c: (BUCKETS.index(c.bucket), -c.size, c.signature))
    return ClusterReport(tuple(clusters))


def traces_from_records(records: Sequence[Mapping[str, object]]) -> list[FailureTrace]:
    """Build traces from JSON-like records with ``id`` and ``output`` keys.

    Optional keys are ``exit_code`` and ``timed_out``; unknown keys are
    rejected so that typos do not silently change the classification.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    allowed = {"id", "output", "exit_code", "timed_out"}
    traces = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        unknown = sorted(str(key) for key in record if key not in allowed)
        if unknown:
            raise ValueError(f"record {index} has unknown keys: {', '.join(unknown)}")
        for required in ("id", "output"):
            if required not in record:
                raise ValueError(f"record {index} is missing {required!r}")
        traces.append(
            FailureTrace(
                trace_id=record["id"],  # type: ignore[arg-type]
                output=record["output"],  # type: ignore[arg-type]
                exit_code=record.get("exit_code"),  # type: ignore[arg-type]
                timed_out=record.get("timed_out", False),  # type: ignore[arg-type]
            )
        )
    return traces
