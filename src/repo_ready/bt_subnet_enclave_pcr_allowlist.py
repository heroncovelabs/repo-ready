"""Verify attested enclave PCR measurements against a pinned release manifest.

A release manifest lists the expected Platform Configuration Register (PCR)
values for one enclave image release.  The manifest itself is pinned by the
SHA-256 digest of its canonical JSON encoding (see :func:`manifest_digest`),
so a validator can carry a single short digest in the public repo while the
full manifest is shipped alongside the release.

:func:`verify_attestation` first checks that the supplied manifest matches the
pinned digest and only then compares every PCR pinned by the manifest with
the attested measurements.  PCRs that the manifest does not pin are ignored.
Digest and measurement comparisons use :func:`hmac.compare_digest`.

All inputs are validated strictly; malformed values raise
:class:`PcrAllowlistError`.  Results are deterministic and independent of the
iteration order of the supplied mappings.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import string
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

HASH_HEX_LENGTHS: Mapping[str, int] = MappingProxyType(
    {"sha256": 64, "sha384": 96, "sha512": 128}
)
MAX_PCR_INDEX = 23
MANIFEST_DIGEST_HEX_LENGTH = 64

_HEX_DIGITS = frozenset(string.hexdigits)

FINDING_DIGEST_MISMATCH = "manifest_digest_mismatch"
FINDING_PCR_MISSING = "pcr_missing"
FINDING_PCR_MISMATCH = "pcr_mismatch"


class PcrAllowlistError(ValueError):
    """Raised for malformed manifests, digests or attested measurements."""


@dataclass(frozen=True)
class ReleaseManifest:
    """Expected PCR values for one enclave release.

    ``pcrs`` is normalized at construction time to an immutable mapping of
    PCR index to lowercase hex measurement, sorted by index.
    """

    release: str
    hash_alg: str
    pcrs: Mapping[int, str]

    def __post_init__(self) -> None:
        if not isinstance(self.release, str) or not self.release.strip():
            raise PcrAllowlistError("release must be a non-empty string")
        if self.release != self.release.strip():
            raise PcrAllowlistError("release must not have surrounding whitespace")
        if self.hash_alg not in HASH_HEX_LENGTHS:
            raise PcrAllowlistError(
                f"unsupported hash_alg {self.hash_alg!r}; "
                f"expected one of {sorted(HASH_HEX_LENGTHS)}"
            )
        pcrs = normalize_measurements(self.pcrs, self.hash_alg)
        if not pcrs:
            raise PcrAllowlistError("manifest must pin at least one PCR")
        object.__setattr__(self, "pcrs", pcrs)

    def to_canonical_json(self) -> str:
        """Return the canonical JSON encoding hashed by :func:`manifest_digest`."""
        payload = {
            "hash_alg": self.hash_alg,
            "pcrs": {str(index): value for index, value in self.pcrs.items()},
            "release": self.release,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, order=True)
class PcrFinding:
    """One reason an attestation failed verification.

    ``pcr`` is ``None`` for manifest-level findings.
    """

    kind: str
    pcr: int | None
    detail: str


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of :func:`verify_attestation`."""

    release: str
    manifest_digest: str
    findings: tuple[PcrFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def summary(self) -> str:
        """Return a short human-readable verdict."""
        if self.ok:
            return f"PASS release {self.release}: all pinned PCRs match"
        lines = [f"FAIL release {self.release}: {len(self.findings)} finding(s)"]
        lines.extend(f"  {finding.kind}: {finding.detail}" for finding in self.findings)
        return "\n".join(lines)


def normalize_measurements(
    measurements: Mapping[int, str], hash_alg: str
) -> Mapping[int, str]:
    """Validate ``measurements`` and return them as a sorted, read-only mapping.

    Keys must be PCR indexes in ``0..MAX_PCR_INDEX`` (ints or decimal
    strings); values must be hex strings of the length ``hash_alg`` implies,
    optionally prefixed with ``0x``.  Values are returned lowercase.
    """
    if hash_alg not in HASH_HEX_LENGTHS:
        raise PcrAllowlistError(f"unsupported hash_alg {hash_alg!r}")
    if not isinstance(measurements, Mapping):
        raise PcrAllowlistError(
            f"measurements must be a mapping, got {type(measurements).__name__}"
        )
    expected_length = HASH_HEX_LENGTHS[hash_alg]
    normalized: dict[int, str] = {}
    for key, value in measurements.items():
        index = _parse_pcr_index(key)
        if index in normalized:
            raise PcrAllowlistError(f"duplicate PCR index {index}")
        normalized[index] = _normalize_hex(value, expected_length, f"PCR{index}")
    return MappingProxyType(dict(sorted(normalized.items())))


def manifest_digest(manifest: ReleaseManifest) -> str:
    """Return the lowercase SHA-256 hex digest pinning ``manifest``."""
    if not isinstance(manifest, ReleaseManifest):
        raise PcrAllowlistError(
            f"expected ReleaseManifest, got {type(manifest).__name__}"
        )
    return hashlib.sha256(manifest.to_canonical_json().encode("utf-8")).hexdigest()


def parse_manifest(text: str) -> ReleaseManifest:
    """Parse a JSON manifest with ``release``, ``hash_alg`` and ``pcrs`` keys."""
    if not isinstance(text, str):
        raise PcrAllowlistError(f"manifest text must be a string, got {type(text).__name__}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PcrAllowlistError(f"manifest is not valid JSON: {exc.msg}") from None
    if not isinstance(data, dict):
        raise PcrAllowlistError("manifest must be a JSON object")
    expected_keys = {"release", "hash_alg", "pcrs"}
    missing = sorted(expected_keys - data.keys())
    if missing:
        raise PcrAllowlistError(f"manifest is missing keys: {', '.join(missing)}")
    unknown = sorted(data.keys() - expected_keys)
    if unknown:
        raise PcrAllowlistError(f"manifest has unknown keys: {', '.join(unknown)}")
    if not isinstance(data["pcrs"], dict):
        raise PcrAllowlistError("manifest pcrs must be a JSON object")
    return ReleaseManifest(
        release=data["release"], hash_alg=data["hash_alg"], pcrs=data["pcrs"]
    )


def verify_attestation(
    attested: Mapping[int, str],
    manifest: ReleaseManifest,
    pinned_digest: str,
) -> VerificationResult:
    """Check ``attested`` PCRs against ``manifest`` pinned by ``pinned_digest``.

    If the manifest does not match ``pinned_digest`` the result carries a
    single :data:`FINDING_DIGEST_MISMATCH` finding and no PCRs are compared,
    because an unpinned manifest cannot be trusted.  Otherwise every PCR the
    manifest pins yields a :data:`FINDING_PCR_MISSING` or
    :data:`FINDING_PCR_MISMATCH` finding when it is absent or differs.
    """
    actual_digest = manifest_digest(manifest)
    expected_digest = _normalize_hex(
        pinned_digest, MANIFEST_DIGEST_HEX_LENGTH, "pinned digest"
    )
    measurements = normalize_measurements(attested, manifest.hash_alg)

    if not hmac.compare_digest(actual_digest, expected_digest):
        finding = PcrFinding(
            FINDING_DIGEST_MISMATCH,
            None,
            f"manifest digest {actual_digest} does not match pinned {expected_digest}",
        )
        return VerificationResult(manifest.release, actual_digest, (finding,))

    findings: list[PcrFinding] = []
    for index, expected in manifest.pcrs.items():
        observed = measurements.get(index)
        if observed is None:
            findings.append(
                PcrFinding(FINDING_PCR_MISSING, index, f"PCR{index} was not attested")
            )
        elif not hmac.compare_digest(observed, expected):
            findings.append(
                PcrFinding(
                    FINDING_PCR_MISMATCH,
                    index,
                    f"PCR{index} attested {observed}, expected {expected}",
                )
            )
    return VerificationResult(manifest.release, actual_digest, tuple(findings))


def _parse_pcr_index(key: object) -> int:
    if isinstance(key, bool):
        raise PcrAllowlistError(f"PCR index must be an integer, got {key!r}")
    if isinstance(key, int):
        index = key
    elif isinstance(key, str) and key.isascii() and key.isdecimal():
        index = int(key)
    else:
        raise PcrAllowlistError(f"PCR index must be an integer, got {key!r}")
    if not 0 <= index <= MAX_PCR_INDEX:
        raise PcrAllowlistError(
            f"PCR index {index} out of range 0..{MAX_PCR_INDEX}"
        )
    return index


def _normalize_hex(value: object, expected_length: int, label: str) -> str:
    if not isinstance(value, str):
        raise PcrAllowlistError(
            f"{label} must be a hex string, got {type(value).__name__}"
        )
    text = value.strip()
    if text[:2].lower() == "0x":
        text = text[2:]
    if len(text) != expected_length:
        raise PcrAllowlistError(
            f"{label} must be {expected_length} hex characters, got {len(text)}"
        )
    if not _HEX_DIGITS.issuperset(text):
        raise PcrAllowlistError(f"{label} must contain only hex characters")
    return text.lower()
