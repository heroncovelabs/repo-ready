"""Content-addressed references to blobs stored outside a repository.

A ``BlobRef`` names a blob by its SHA-256 digest, byte size and media type, so a
public repo or a private repo can point at external content without carrying
it.  A ``BlobRefManifest`` is a sorted, duplicate-free set of such references
with one canonical JSON form, so equal manifests always serialize to identical
bytes and share one digest.

Digests are written ``sha256:`` followed by 64 lowercase hex characters.  Media
types are ``type/subtype`` using RFC 6838 restricted names, without parameters
or wildcards, and are stored lowercase.  Invalid input raises ``BlobRefError``,
whose message names the failing field but never echoes the rejected value.
Nothing here touches the network or opens files; callers supply the bytes or a
binary stream.

Maintained by The Ormas team.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import BinaryIO

SCHEMA_VERSION = "1"
MAX_SIZE = 2**63 - 1

_CHUNK_SIZE = 1 << 16
_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
_NAME = r"[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,126}"
_MEDIA_TYPE_RE = re.compile(f"{_NAME}/{_NAME}")
_REF_KEYS = frozenset({"digest", "size", "media_type"})
_MANIFEST_KEYS = frozenset({"schema_version", "blobs"})


class BlobRefError(ValueError):
    """Raised when a blob reference or manifest is invalid."""


@dataclass(frozen=True, order=True)
class BlobRef:
    """One external blob, identified by the SHA-256 digest of its content."""

    digest: str
    size: int
    media_type: str

    def __post_init__(self) -> None:
        if not isinstance(self.digest, str) or not _DIGEST_RE.fullmatch(self.digest):
            raise BlobRefError("digest must be 'sha256:' and 64 lowercase hex characters")
        if (
            not isinstance(self.size, int)
            or isinstance(self.size, bool)
            or not 0 <= self.size <= MAX_SIZE
        ):
            raise BlobRefError("size must be an integer from 0 to 2**63 - 1")
        if not isinstance(self.media_type, str) or not _MEDIA_TYPE_RE.fullmatch(
            self.media_type
        ):
            raise BlobRefError("media_type must be 'type/subtype' without parameters")
        object.__setattr__(self, "media_type", self.media_type.lower())

    @classmethod
    def from_bytes(cls, data: bytes, media_type: str) -> BlobRef:
        """Build the reference that describes ``data``."""
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        return cls(digest, memoryview(data).nbytes, media_type)

    @classmethod
    def from_stream(cls, stream: BinaryIO, media_type: str) -> BlobRef:
        """Build a reference by reading ``stream`` to its end in chunks."""
        hasher = hashlib.sha256()
        size = 0
        while chunk := stream.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
        return cls("sha256:" + hasher.hexdigest(), size, media_type)

    @classmethod
    def from_dict(cls, value: object) -> BlobRef:
        """Parse a mapping with exactly ``digest``, ``size`` and ``media_type``."""
        if not isinstance(value, dict) or value.keys() != _REF_KEYS:
            raise BlobRefError("blob must have exactly digest, size and media_type")
        return cls(value["digest"], value["size"], value["media_type"])

    def to_dict(self) -> dict[str, str | int]:
        """Return the JSON-ready form of this reference."""
        return {"digest": self.digest, "size": self.size, "media_type": self.media_type}

    def matches(self, data: bytes) -> bool:
        """True when ``data`` has this reference's size and digest."""
        actual = BlobRef.from_bytes(data, self.media_type)
        return (actual.digest, actual.size) == (self.digest, self.size)


@dataclass(frozen=True)
class BlobRefManifest:
    """A set of blob references, held sorted by digest.

    Exact duplicates collapse to one entry.  Two references that share a digest
    but disagree on size or media type are rejected.
    """

    blobs: tuple[BlobRef, ...] = ()

    def __post_init__(self) -> None:
        by_digest: dict[str, BlobRef] = {}
        for ref in self.blobs:
            if not isinstance(ref, BlobRef):
                raise BlobRefError("blobs must contain only BlobRef values")
            if by_digest.setdefault(ref.digest, ref) != ref:
                raise BlobRefError("blobs with the same digest have conflicting metadata")
        object.__setattr__(self, "blobs", tuple(sorted(by_digest.values())))

    @classmethod
    def of(cls, refs: Iterable[BlobRef]) -> BlobRefManifest:
        """Build a manifest from any iterable of references."""
        return cls(tuple(refs))

    @property
    def total_size(self) -> int:
        """Combined byte size of the distinct blobs."""
        return sum(ref.size for ref in self.blobs)

    @property
    def digest(self) -> str:
        """SHA-256 digest of the canonical JSON form."""
        return "sha256:" + hashlib.sha256(self.to_json().encode("ascii")).hexdigest()

    def get(self, digest: str) -> BlobRef | None:
        """Return the reference with ``digest``, or ``None`` if absent."""
        return next((ref for ref in self.blobs if ref.digest == digest), None)

    def to_json(self) -> str:
        """Canonical JSON: sorted keys, no whitespace, blobs sorted by digest."""
        document = {
            "schema_version": SCHEMA_VERSION,
            "blobs": [ref.to_dict() for ref in self.blobs],
        }
        return json.dumps(document, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> BlobRefManifest:
        """Parse a manifest, rejecting unknown, missing or repeated keys."""
        try:
            document = json.loads(text, object_pairs_hook=_unique_object)
        except BlobRefError:
            raise
        except (ValueError, TypeError, RecursionError):
            # The decoder's exception carries the input, so it is not chained.
            raise BlobRefError("manifest is not valid JSON") from None
        if not isinstance(document, dict) or document.keys() != _MANIFEST_KEYS:
            raise BlobRefError("manifest must have exactly schema_version and blobs")
        if document["schema_version"] != SCHEMA_VERSION:
            raise BlobRefError("unsupported schema_version")
        if not isinstance(document["blobs"], list):
            raise BlobRefError("blobs must be a list")
        return cls.of(BlobRef.from_dict(item) for item in document["blobs"])


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise BlobRefError("manifest has a repeated key")
    return result
