"""Check that two builds of a tar archive yield a reproducible manifest.

``check_deterministic_tar_manifest`` reads two archives (plain or
gzip/bzip2/xz compressed) without extracting them and verifies that:

- member paths appear in ascending byte order of the full path, with no
  duplicates (so ``a``, ``a.txt``, ``a/b`` is the sorted order);
- every member of both builds carries the same fixed ``mtime``;
- both builds contain the same member paths, and each pair has the same type,
  link target and, for regular files, SHA-256 content digest.

An archive with no members, or one that does not end cleanly in zero-filled
end-of-archive blocks, never passes.  Ownership, permission bits and the
compression wrapper (such as the gzip header timestamp) are not checked; see
:mod:`repo_ready.artifact_verify` for attribute-level diffs.

The check applies equally to a public repo, a private repo or a Graded
delivery.  Reports contain no host paths, so the same inputs always produce the
same output.
"""

from __future__ import annotations

import hashlib
import lzma
import tarfile
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

BUILDS = ("a", "b")

_CHUNK_SIZE = 1 << 16
_READ_ERRORS = (
    OSError,
    EOFError,
    ValueError,
    OverflowError,
    tarfile.TarError,
    zlib.error,
    lzma.LZMAError,
)


class TarManifestError(ValueError):
    """Raised when a build is not a complete, readable tar archive."""


@dataclass(frozen=True)
class ManifestEntry:
    """One archive member, in the order it is stored.

    ``sha256`` is set only for regular files and ``linkname`` only for symbolic
    and hard links.
    """

    path: str
    kind: str
    mtime: int | float
    sha256: str | None
    linkname: str | None


@dataclass(frozen=True)
class Finding:
    """One reproducibility violation.

    ``build`` is ``"a"``, ``"b"`` or ``"both"`` (a difference between them).
    ``path`` is empty when the finding concerns a whole archive.
    """

    code: str
    build: str
    path: str
    detail: str


@dataclass(frozen=True)
class ManifestReport:
    """Result of checking two builds.

    ``fixed_mtime`` is the timestamp every member was required to carry; it is
    ``None`` only if none was given and neither build has any member.
    ``findings`` is sorted by code, path, build and detail.
    """

    fixed_mtime: int | float | None
    manifest_a: tuple[ManifestEntry, ...]
    manifest_b: tuple[ManifestEntry, ...]
    findings: tuple[Finding, ...]

    @property
    def passed(self) -> bool:
        """True when both builds satisfy every check."""
        return not self.findings

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable form of the report."""
        return {
            "status": "PASS" if self.passed else "FAIL",
            "fixed_mtime": self.fixed_mtime,
            "manifest_a": [asdict(entry) for entry in self.manifest_a],
            "manifest_b": [asdict(entry) for entry in self.manifest_b],
            "findings": [asdict(finding) for finding in self.findings],
        }


def read_manifest(path: str | Path) -> tuple[ManifestEntry, ...]:
    """Return the manifest of the tar archive at ``path`` in stored order.

    Raises :class:`TarManifestError` if ``path`` is not a regular file holding
    a complete tar archive.  The message never includes paths or contents.
    """
    path = Path(path)
    entries: list[ManifestEntry] = []
    try:
        if not path.is_file():
            raise TarManifestError("build is not a regular file")
        with tarfile.open(path, "r:*") as archive:
            for member in archive:
                entries.append(_entry(archive, member))
            _require_clean_end(archive)
    except TarManifestError:
        raise
    except _READ_ERRORS as exc:
        raise TarManifestError("build is not a readable tar archive") from exc
    return tuple(entries)


def check_deterministic_tar_manifest(
    build_a: str | Path,
    build_b: str | Path,
    *,
    fixed_mtime: int | None = None,
) -> ManifestReport:
    """Verify that ``build_a`` and ``build_b`` are reproducible builds.

    ``fixed_mtime`` is the required member timestamp, typically the value of
    ``SOURCE_DATE_EPOCH`` used by the build.  When omitted, the first member of
    ``build_a`` (or of ``build_b`` if ``build_a`` is empty) sets it.

    Raises ``ValueError`` if ``fixed_mtime`` is not a non-negative integer and
    :class:`TarManifestError` if either build cannot be read.
    """
    if fixed_mtime is not None and (
        isinstance(fixed_mtime, bool)
        or not isinstance(fixed_mtime, int)
        or fixed_mtime < 0
    ):
        raise ValueError("fixed_mtime must be a non-negative integer")

    manifests = (read_manifest(build_a), read_manifest(build_b))
    required: int | float | None = fixed_mtime
    if required is None:
        required = next((entry.mtime for m in manifests for entry in m), None)

    findings: set[Finding] = set()
    for build, manifest in zip(BUILDS, manifests):
        findings.update(_check_build(build, manifest, required))
    findings.update(_compare(*manifests))

    return ManifestReport(
        fixed_mtime=required,
        manifest_a=manifests[0],
        manifest_b=manifests[1],
        findings=tuple(
            sorted(findings, key=lambda f: (f.code, f.path, f.build, f.detail))
        ),
    )


def _check_build(
    build: str,
    manifest: tuple[ManifestEntry, ...],
    fixed_mtime: int | float | None,
) -> list[Finding]:
    """Findings that concern one build on its own."""
    if not manifest:
        return [Finding("empty_archive", build, "", "archive has no members")]
    findings: list[Finding] = []
    seen: set[str] = set()
    previous: str | None = None
    for entry in manifest:
        if entry.path in seen:
            findings.append(
                Finding("duplicate_path", build, entry.path, "path is stored twice")
            )
        seen.add(entry.path)
        if previous is not None and _sort_key(entry.path) < _sort_key(previous):
            findings.append(
                Finding(
                    "unsorted_path", build, entry.path, f"stored after {previous!r}"
                )
            )
        previous = entry.path
        if entry.mtime != fixed_mtime:
            findings.append(
                Finding(
                    "mtime_not_fixed",
                    build,
                    entry.path,
                    f"mtime {entry.mtime} != {fixed_mtime}",
                )
            )
    return findings


def _compare(
    manifest_a: tuple[ManifestEntry, ...], manifest_b: tuple[ManifestEntry, ...]
) -> list[Finding]:
    """Findings that concern differences between the builds.

    For a duplicated path the last occurrence is compared, matching what
    extraction would leave on disk.
    """
    a = {entry.path: entry for entry in manifest_a}
    b = {entry.path: entry for entry in manifest_b}
    findings = [
        Finding(
            "missing_member",
            "b" if path in a else "a",
            path,
            "present only in the other build",
        )
        for path in a.keys() ^ b.keys()
    ]
    for path in a.keys() & b.keys():
        for code, field in (
            ("type_mismatch", "kind"),
            ("link_mismatch", "linkname"),
            ("digest_mismatch", "sha256"),
        ):
            left = getattr(a[path], field)
            right = getattr(b[path], field)
            if left != right:
                findings.append(Finding(code, "both", path, f"{left} != {right}"))
    return findings


def _sort_key(path: str) -> bytes:
    return path.encode("utf-8", "surrogateescape")


def _entry(archive: tarfile.TarFile, member: tarfile.TarInfo) -> ManifestEntry:
    sha256 = None
    if member.isreg():
        digest = hashlib.sha256()
        with archive.extractfile(member) as stream:
            while chunk := stream.read(_CHUNK_SIZE):
                digest.update(chunk)
        sha256 = digest.hexdigest()
    return ManifestEntry(
        path=member.name,
        kind=_kind(member),
        mtime=member.mtime,
        sha256=sha256,
        linkname=member.linkname if member.issym() or member.islnk() else None,
    )


def _kind(member: tarfile.TarInfo) -> str:
    for kind, matches in (
        ("file", member.isreg),
        ("dir", member.isdir),
        ("symlink", member.issym),
        ("hardlink", member.islnk),
        ("fifo", member.isfifo),
        ("chardev", member.ischr),
        ("blockdev", member.isblk),
    ):
        if matches():
            return kind
    return "other"


def _require_clean_end(archive: tarfile.TarFile) -> None:
    """Reject truncation or a corrupt header after the first member.

    ``tarfile`` silently stops iterating in both cases, which would let two
    damaged builds match on their leading members alone.
    """
    archive.fileobj.seek(archive.offset)
    length = 0
    while chunk := archive.fileobj.read(_CHUNK_SIZE):
        if chunk.count(0) != len(chunk):
            raise TarManifestError("build has a corrupt or truncated member header")
        length += len(chunk)
    if length < tarfile.BLOCKSIZE:
        raise TarManifestError("build is missing its end-of-archive marker")
