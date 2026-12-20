"""Emit a minimal CycloneDX-compatible SBOM from a dependency inventory.

``generateCycloneDxLite(components)`` turns an injected inventory -- an
iterable of component mappings -- into a JSON-ready CycloneDX 1.5 document.
Nothing is read from disk or the network and no clock or random source is
consulted: the document depends only on the supplied inventory.

Inventory shape
---------------
Each component is a mapping with these keys (any other key is ignored):

- ``name`` (required): non-blank string;
- ``version``: string, omitted from the output when absent or ``None``;
- ``group``: string such as a Maven group id or npm scope;
- ``type``: a CycloneDX component type, ``"library"`` by default;
- ``purl``: package URL string;
- ``licenses``: iterable of license strings (never a bare string).

Strings are stripped of surrounding whitespace and blank optional strings
count as absent.  A license that looks like an SPDX identifier (letters,
digits, ``.``, ``-`` and ``+`` only) is emitted as ``{"license": {"id": ...}}``,
anything else as ``{"license": {"name": ...}}``; licenses are de-duplicated
and sorted.

Ordering and identity
---------------------
Every component gets a ``bom-ref``: its ``purl`` when given, otherwise
``group/name@version`` with the absent parts left out.  Components are sorted
by ``(group, name, version, type, bom-ref)`` so input order never matters.
Exact duplicates collapse to one entry; two different components sharing a
``bom-ref`` raise ``ValueError``.

The ``serialNumber`` is a ``urn:uuid:`` name-based (version 5) UUID computed
from the canonical JSON of the sorted components, so equal inventories always
produce the same serial number and any content change produces a new one.

Errors
------
``TypeError`` when ``components`` is a bare string, a mapping or not
iterable, a component is not a mapping, a field has the wrong type or
``licenses`` is a bare string.  ``ValueError`` for a blank ``name``, an
unknown component ``type`` or conflicting components with the same
``bom-ref``.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterable, Mapping
from typing import TypedDict

__all__ = [
    "COMPONENT_TYPES",
    "CycloneDxDocument",
    "generateCycloneDxLite",
    "generate_cyclonedx_lite",
]

#: Component types defined by the CycloneDX 1.5 specification.
COMPONENT_TYPES = frozenset(
    {
        "application",
        "container",
        "cryptographic-asset",
        "data",
        "device",
        "device-driver",
        "file",
        "firmware",
        "framework",
        "library",
        "machine-learning-model",
        "operating-system",
        "platform",
    }
)

_SPEC_VERSION = "1.5"
_SPDX_ID = re.compile(r"[A-Za-z0-9.+-]+")
#: Fixed namespace so serial numbers depend on the inventory content alone.
_SERIAL_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://cyclonedx.org/repo-ready/lite")


class CycloneDxDocument(TypedDict):
    """The top-level CycloneDX document returned by :func:`generateCycloneDxLite`."""

    bomFormat: str
    specVersion: str
    serialNumber: str
    version: int
    components: list[dict[str, object]]


def generateCycloneDxLite(components: Iterable[Mapping[str, object]]) -> CycloneDxDocument:
    """Return a CycloneDX document listing ``components`` in a stable order.

    Raises ``TypeError`` for wrongly typed inputs and ``ValueError`` for a
    blank name, an unknown component type or conflicting duplicate entries.
    """
    if isinstance(components, (str, bytes, bytearray, Mapping)) or not isinstance(
        components, Iterable
    ):
        raise TypeError("components must be an iterable of component mappings")
    by_ref: dict[str, dict[str, object]] = {}
    for entry in components:
        component = _normalize_component(entry)
        ref = str(component["bom-ref"])
        existing = by_ref.setdefault(ref, component)
        if existing != component:
            raise ValueError("conflicting components share the same bom-ref")
    ordered = sorted(by_ref.values(), key=_sort_key)
    canonical = json.dumps(ordered, sort_keys=True, separators=(",", ":"))
    return {
        "bomFormat": "CycloneDX",
        "specVersion": _SPEC_VERSION,
        "serialNumber": f"urn:uuid:{uuid.uuid5(_SERIAL_NAMESPACE, canonical)}",
        "version": 1,
        "components": ordered,
    }


#: Snake-case spelling of :func:`generateCycloneDxLite`.
generate_cyclonedx_lite = generateCycloneDxLite


def _normalize_component(entry: object) -> dict[str, object]:
    """Validate one inventory entry and return its CycloneDX component dict."""
    if not isinstance(entry, Mapping):
        raise TypeError("component must be a mapping")
    name = _optional_text(entry, "name")
    if name is None:
        if not isinstance(entry.get("name"), str):
            raise TypeError("component name must be a string")
        raise ValueError("component name must not be blank")
    version = _optional_text(entry, "version")
    group = _optional_text(entry, "group")
    purl = _optional_text(entry, "purl")
    component_type = _optional_text(entry, "type") or "library"
    if component_type not in COMPONENT_TYPES:
        raise ValueError("component type is not a CycloneDX component type")

    component: dict[str, object] = {
        "type": component_type,
        "bom-ref": purl or _ref(group, name, version),
    }
    if group is not None:
        component["group"] = group
    component["name"] = name
    if version is not None:
        component["version"] = version
    if purl is not None:
        component["purl"] = purl
    licenses = _licenses(entry.get("licenses"))
    if licenses:
        component["licenses"] = licenses
    return component


def _optional_text(entry: Mapping[str, object], key: str) -> str | None:
    """Return the stripped string at ``key``, or ``None`` when absent or blank."""
    value = entry.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"component {key} must be a string, got {type(value).__name__}")
    return value.strip() or None


def _ref(group: str | None, name: str, version: str | None) -> str:
    """Return the ``group/name@version`` reference, leaving absent parts out."""
    ref = f"{group}/{name}" if group else name
    return f"{ref}@{version}" if version else ref


def _licenses(value: object) -> list[dict[str, dict[str, str]]]:
    """Return sorted, de-duplicated CycloneDX license choices for ``value``."""
    if value is None:
        return []
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Iterable):
        raise TypeError("component licenses must be an iterable of strings")
    names: set[str] = set()
    for license_name in value:
        if not isinstance(license_name, str):
            raise TypeError("component license must be a string")
        if license_name.strip():
            names.add(license_name.strip())
    return [
        {"license": {"id" if _SPDX_ID.fullmatch(name) else "name": name}}
        for name in sorted(names)
    ]


def _sort_key(component: Mapping[str, object]) -> tuple[str, ...]:
    """Return the stable ordering key of a normalized component."""
    return tuple(
        str(component.get(key, "")) for key in ("group", "name", "version", "type", "bom-ref")
    )
