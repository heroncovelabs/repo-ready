"""Compare two OpenAPI 3.x documents and classify their API changes.

Pure standard library.  :func:`compare_openapi_specs` takes a ``base`` and a
``candidate`` document (mappings) and returns a :class:`DiffResult` holding
sorted :class:`ChangeRecord` entries and the ``has_breaking_changes`` verdict.

Breaking kinds:

``endpoint_removed``
    A path and HTTP method that only ``base`` declares.
``parameter_required``
    A new required parameter, or an optional one that became required.
``request_body_required``
    A request body that is required now and was not before.
``request_property_required``
    A request schema field that is required now and was not before.
``enum_narrowed``
    A parameter, request or response schema that lost enum values, or gained
    an ``enum`` where it had none.
``response_property_removed``
    A response schema property that ``candidate`` no longer declares.
``response_status_removed``, ``request_media_type_removed``,
``response_media_type_removed``
    A status code or media type that only ``base`` declares.

Non-breaking kinds are ``endpoint_added``, ``parameter_added`` (optional),
``parameter_removed``, ``request_body_added`` (optional),
``request_body_removed``, ``request_media_type_added``,
``request_property_added`` (optional), ``request_property_removed``,
``enum_widened``, ``response_status_added``, ``response_media_type_added``
and ``response_property_added``.

The compared subset of schemas is ``properties``, ``required``, ``enum``,
``items`` and ``allOf``, followed recursively through local ``$ref``
pointers (from OpenAPI 3.1, together with any keywords beside the ``$ref``).
Other keywords (such as ``type``, ``oneOf`` or ``anyOf``) are not
compared.  Paths are matched by their exact key.

Changes are sorted by path, then method in :data:`HTTP_METHODS` order, then
location and kind.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ChangeRecord",
    "DiffResult",
    "compare_openapi_specs",
]

#: Change kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "parameter_required",
        "request_body_required",
        "request_property_required",
        "request_media_type_removed",
        "enum_narrowed",
        "response_property_removed",
        "response_status_removed",
        "response_media_type_removed",
    }
)

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method.  ``location`` names the changed
    element inside the operation, for example ``parameter.query.limit`` or
    ``response.200.application/json.items[].id``; it is empty for endpoint
    changes.
    """

    kind: str
    path: str
    method: str
    location: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records and the gate verdict."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _object(node: object, label: str) -> Mapping:
    """Return ``node`` as an object, treating ``None`` as an empty one."""
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


def _array(node: object, label: str) -> list:
    """Return ``node`` as an array, treating ``None`` as an empty one."""
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{label} must be an array, got {type(node).__name__}")
    return node


def _resolve(document: Mapping, node: object, label: str) -> Mapping:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = _target(document, ref, label)
    return _object(node, label)


def _target(document: Mapping, ref: str, label: str) -> object:
    """Return the node that the local pointer ``ref`` names, without following it."""
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"{label}: unresolved $ref {ref!r}")
        node = node[token]
    return node


@dataclass
class _Schema:
    """The compared parts of a schema, merged across ``allOf`` members."""

    key: frozenset[int]
    properties: dict[str, list]
    required: set[str]
    enum: dict[str, object] | None
    items: list


def _schema(document: Mapping, nodes: list, label: str) -> _Schema:
    """Merge the schemas in ``nodes``, all of which apply to the same value.

    From OpenAPI 3.1, keywords beside a ``$ref`` apply together with the
    referenced schema.  Earlier versions ignore them.
    """
    version = str(document.get("openapi", ""))
    ref_siblings_apply = version.startswith("3.") and not version.startswith("3.0")
    merged = _Schema(frozenset(), {}, set(), None, [])
    seen: set[int] = set()
    pending = list(nodes)
    while pending:
        node = pending.pop(0)
        leaf = _resolve(document, node, label)
        # ``_resolve`` has validated the whole chain; keep this link's keywords.
        referrer = ref_siblings_apply and isinstance(node, Mapping) and "$ref" in node
        if referrer:
            leaf = node
        if id(leaf) in seen:
            continue
        seen.add(id(leaf))
        if referrer:
            pending.append(_target(document, leaf["$ref"], label))
        pending.extend(_array(leaf.get("allOf"), f"{label}: 'allOf'"))
        for name, child in _object(leaf.get("properties"), f"{label}: 'properties'").items():
            merged.properties.setdefault(name, []).append(child)
        for name in _array(leaf.get("required"), f"{label}: 'required'"):
            if not isinstance(name, str):
                raise ValueError(f"{label}: 'required' entries must be strings, got {name!r}")
            merged.required.add(name)
        if "enum" in leaf:
            values = {
                json.dumps(value, sort_keys=True, default=str): value
                for value in _array(leaf["enum"], f"{label}: 'enum'")
            }
            if merged.enum is not None:
                values = {key: values[key] for key in values if key in merged.enum}
            merged.enum = values
        if "items" in leaf:
            merged.items.append(leaf["items"])
    merged.key = frozenset(seen)
    return merged


class _Comparer:
    """Collect the change records between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, location: str, detail: str) -> None:
        message = f"{self.method.upper()} {self.path}: {detail}"
        self.changes.append(
            ChangeRecord(
                kind, self.path, self.method, location, kind in BREAKING_KINDS, message
            )
        )

    def endpoints(self, document: Mapping, label: str) -> dict:
        """Map ``(path, method)`` to ``(path item, operation)``."""
        result: dict[tuple[str, str], tuple[Mapping, Mapping]] = {}
        for path, raw in _object(document.get("paths"), f"{label}: 'paths'").items():
            if str(path).startswith("x-"):
                continue
            item = _resolve(document, raw, f"{label} {path}")
            for method in HTTP_METHODS:
                if method in item:
                    operation = _object(item[method], f"{label} {method} {path}")
                    result[(path, method)] = (item, operation)
        return result

    def run(self) -> None:
        old = self.endpoints(self.base, "base")
        new = self.endpoints(self.candidate, "candidate")
        for key in sorted(old.keys() | new.keys()):
            self.path, self.method = key
            if key not in new:
                self.add("endpoint_removed", "", "endpoint was removed")
            elif key not in old:
                self.add("endpoint_added", "", "endpoint was added")
            else:
                self.parameters(old[key], new[key])
                self.request_body(old[key][1], new[key][1])
                self.responses(old[key][1], new[key][1])

    def parameter_map(self, document: Mapping, endpoint: tuple, label: str) -> dict:
        """Map ``(in, name)`` to each effective parameter of ``endpoint``."""
        result: dict[tuple[str, str], Mapping] = {}
        # Operation parameters come second so that they override path-level ones.
        for owner in endpoint:
            for entry in _array(owner.get("parameters"), f"{label}: 'parameters'"):
                parameter = _resolve(document, entry, f"{label} parameter")
                name, place = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(place, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                # HTTP header names are case-insensitive.
                result[(place, name.lower() if place == "header" else name)] = parameter
        return result

    def parameters(self, old_endpoint: tuple, new_endpoint: tuple) -> None:
        label = f"{self.method} {self.path}"
        old = self.parameter_map(self.base, old_endpoint, f"base {label}")
        new = self.parameter_map(self.candidate, new_endpoint, f"candidate {label}")
        for key in sorted(old.keys() | new.keys()):
            place = key[0]
            name = (new.get(key) or old[key])["name"]
            location = f"parameter.{place}.{name}"
            if key not in new:
                self.add("parameter_removed", location, f"{place} parameter {name!r} was removed")
                continue
            required = place == "path" or new[key].get("required") is True
            was_required = key in old and (place == "path" or old[key].get("required") is True)
            if required and not was_required:
                self.add("parameter_required", location, f"{place} parameter {name!r} is required")
            elif key not in old:
                self.add("parameter_added", location, f"optional {place} parameter {name!r} added")
            if key in old:
                self.schemas(
                    "parameter",
                    location,
                    [old[key]["schema"]] if "schema" in old[key] else [],
                    [new[key]["schema"]] if "schema" in new[key] else [],
                )

    def request_body(self, old_operation: Mapping, new_operation: Mapping) -> None:
        label = f"{self.method} {self.path} requestBody"
        old = _resolve(self.base, old_operation.get("requestBody"), f"base {label}")
        new = _resolve(self.candidate, new_operation.get("requestBody"), f"candidate {label}")
        newly_required = new.get("required") is True and old.get("required") is not True
        if newly_required:
            self.add("request_body_required", "request", "request body is required")
        if "requestBody" not in old_operation:
            if "requestBody" in new_operation and not newly_required:
                # Clients may keep sending no body, so its fields cannot break them.
                self.add("request_body_added", "request", "optional request body added")
            if newly_required:
                for media, value in _object(new.get("content"), f"{label}: 'content'").items():
                    media_object = _object(value, f"{label}: {media}")
                    if "schema" in media_object:
                        self.schemas(
                            "request", f"request.{media}", [], [media_object["schema"]]
                        )
        elif "requestBody" not in new_operation:
            self.add("request_body_removed", "request", "request body was removed")
        else:
            self.content("request", "request", old, new)

    def responses(self, old_operation: Mapping, new_operation: Mapping) -> None:
        label = f"{self.method} {self.path} responses"
        # Status codes may be integers when the document was loaded from YAML.
        old, new = (
            {
                str(code): response
                for code, response in _object(operation.get("responses"), label).items()
                if not str(code).startswith("x-")
            }
            for operation in (old_operation, new_operation)
        )
        for code in sorted(old.keys() | new.keys()):
            location = f"response.{code}"
            if code not in new:
                self.add("response_status_removed", location, f"response {code} was removed")
            elif code not in old:
                self.add("response_status_added", location, f"response {code} was added")
            else:
                self.content(
                    "response",
                    location,
                    _resolve(self.base, old[code], f"base {label} {code}"),
                    _resolve(self.candidate, new[code], f"candidate {label} {code}"),
                )

    def content(self, side: str, prefix: str, old: Mapping, new: Mapping) -> None:
        """Compare the media types of a request body or a response."""
        label = f"{self.method} {self.path} {prefix}: 'content'"
        old_content = _object(old.get("content"), label)
        new_content = _object(new.get("content"), label)
        for media in sorted(old_content.keys() | new_content.keys()):
            location = f"{prefix}.{media}"
            if media not in new_content:
                self.add(f"{side}_media_type_removed", location, f"{location} was removed")
            elif media not in old_content:
                self.add(f"{side}_media_type_added", location, f"{location} was added")
            else:
                before = _object(old_content[media], label)
                after = _object(new_content[media], label)
                self.schemas(
                    side,
                    location,
                    [before["schema"]] if "schema" in before else [],
                    [after["schema"]] if "schema" in after else [],
                )

    def schemas(
        self,
        side: str,
        location: str,
        old_nodes: list,
        new_nodes: list,
        ancestors: frozenset = frozenset(),
    ) -> None:
        """Compare two schemas; ``side`` is request, response or parameter."""
        label = f"{self.method} {self.path} {location}"
        old = _schema(self.base, old_nodes, f"base {label}")
        new = _schema(self.candidate, new_nodes, f"candidate {label}")
        visit = (old.key, new.key)
        if visit in ancestors or not (old.key or new.key):
            return
        ancestors = ancestors | {visit}
        self.enums(location, old.enum, new.enum)

        if side != "response":
            for name in sorted(new.required - old.required):
                self.add(
                    "request_property_required",
                    f"{location}.{name}",
                    f"{location}.{name} is required",
                )
        for name in sorted(old.properties.keys() | new.properties.keys()):
            child = f"{location}.{name}"
            if name not in new.properties:
                kind = "response" if side == "response" else "request"
                self.add(f"{kind}_property_removed", child, f"{child} was removed")
            elif name not in old.properties:
                if side == "response":
                    self.add("response_property_added", child, f"{child} was added")
                elif name not in new.required:
                    self.add("request_property_added", child, f"optional {child} was added")
            else:
                self.schemas(
                    side, child, old.properties[name], new.properties[name], ancestors
                )
        self.schemas(side, f"{location}[]", old.items, new.items, ancestors)

    def enums(self, location: str, old: dict | None, new: dict | None) -> None:
        if old is None and new is None:
            return
        if old is None:
            allowed = ", ".join(sorted(new))
            self.add("enum_narrowed", location, f"{location} is now limited to [{allowed}]")
        elif new is None:
            self.add("enum_widened", location, f"{location} no longer has an enum")
        elif old.keys() - new.keys():
            removed = ", ".join(sorted(old.keys() - new.keys()))
            self.add("enum_narrowed", location, f"{location} enum lost [{removed}]")
        elif new.keys() - old.keys():
            added = ", ".join(sorted(new.keys() - old.keys()))
            self.add("enum_widened", location, f"{location} enum gained [{added}]")


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def compare_openapi_specs(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare the OpenAPI 3.x documents ``base`` and ``candidate``.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The sorted changes and whether any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparer = _Comparer(base, candidate)
    comparer.run()
    changes = tuple(sorted(comparer.changes, key=_sort_key))
    return DiffResult(changes, any(change.breaking for change in changes))
