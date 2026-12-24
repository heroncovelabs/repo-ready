"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
specification (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding sorted :class:`ChangeRecord` entries and a
``has_breaking_changes`` gate verdict.

A change is *breaking* when a client written against the base document may
stop working against the candidate.  The subset compared and the kinds
reported are:

Paths and operations
    ``path_removed`` / ``operation_removed`` (breaking),
    ``path_added`` / ``operation_added`` (non-breaking).
Parameters (keyed by ``in`` and ``name``; path-level ones are inherited)
    ``parameter_removed`` and ``parameter_required`` (breaking),
    ``parameter_added`` (breaking only when required),
    ``parameter_optional`` (non-breaking).
Request bodies
    ``request_body_removed`` and ``request_body_required`` (breaking),
    ``request_body_added`` (breaking only when required),
    ``request_body_optional`` (non-breaking).
Responses
    ``response_removed`` (breaking), ``response_added`` (non-breaking).
Media types of request and response content
    ``media_type_removed`` (breaking), ``media_type_added`` (non-breaking).
Schemas of parameters, request bodies and responses
    ``property_removed``, ``type_changed`` and ``enum_narrowed`` (breaking);
    ``enum_widened`` (non-breaking).  ``property_added`` and
    ``property_required`` are breaking in requests when the property is
    required, and non-breaking in responses.  ``property_optional`` is
    breaking in responses (clients may rely on the field) and non-breaking in
    requests.

Schemas are walked recursively through ``properties`` and ``items``.  Local
``$ref`` pointers (``#/components/...``) are resolved against their own
document; recursive schemas are visited once per pair of references.

Records are sorted by path, method, location, kind and message, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item, in reporting order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_Operation = tuple[str, str]


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``path`` is the URL template (``/pets/{id}``) and ``method`` the upper-case
    HTTP method, empty for path-level changes.  ``location`` narrows the change
    within the operation, for example ``parameter:query:limit`` or
    ``response:200:application/json#/properties/id``; it is empty for path and
    operation additions and removals.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted change records produced by :func:`diff_openapi`."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _child(pointer: str, *tokens: str) -> str:
    for token in tokens:
        pointer += "/" + token.replace("~", "~0").replace("/", "~1")
    return pointer


def _ref(node: object) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


def _resolve(spec: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` chains in ``node``; other refs are left as-is."""
    seen: set[str] = set()
    while (ref := _ref(node)) is not None and ref.startswith("#/"):
        if ref in seen:
            raise ValueError(f"circular $ref chain at {ref}")
        seen.add(ref)
        node = spec
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolvable $ref {ref}")
            node = node[token]
    return _mapping(node)


def _parameters(spec: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Return the operation's effective parameters keyed by ``(in, name)``."""
    parameters: dict[tuple[str, str], Mapping] = {}
    for declared in (path_item.get("parameters") or (), operation.get("parameters") or ()):
        for node in declared:
            parameter = _resolve(spec, node)
            parameters[(str(parameter.get("in", "")), str(parameter.get("name", "")))] = parameter
    return parameters


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(self, operation: _Operation, location: str, kind: str, breaking: bool, message: str) -> None:
        path, method = operation
        self.changes.append(ChangeRecord(path, method.upper(), location, kind, breaking, message))

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add((path, ""), "", "path_removed", True, f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add((path, ""), "", "path_added", False, f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            old_item = _resolve(self.base, old_paths[path])
            new_item = _resolve(self.candidate, new_paths[path])
            self.compare_path_item(path, old_item, new_item)

    def compare_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            operation = (path, method)
            label = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(operation, "", "operation_removed", True, f"operation {label} was removed")
            elif method in new_item and method not in old_item:
                self.add(operation, "", "operation_added", False, f"operation {label} was added")
            elif method in old_item:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.compare_parameters(
                    operation,
                    _parameters(self.base, old_item, old_op),
                    _parameters(self.candidate, new_item, new_op),
                )
                self.compare_request_body(operation, old_op, new_op)
                self.compare_responses(operation, old_op, new_op)

    def compare_parameters(
        self,
        operation: _Operation,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            location = f"parameter:{key[0]}:{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            before, after = old.get(key), new.get(key)
            if after is None:
                self.add(operation, location, "parameter_removed", True, f"{label} was removed")
            elif before is None:
                required = bool(after.get("required"))
                state = "required" if required else "optional"
                self.add(operation, location, "parameter_added", required, f"{state} {label} was added")
            else:
                was_required, is_required = bool(before.get("required")), bool(after.get("required"))
                if is_required and not was_required:
                    self.add(operation, location, "parameter_required", True, f"{label} is now required")
                elif was_required and not is_required:
                    self.add(operation, location, "parameter_optional", False, f"{label} is no longer required")
                self.compare_schema(
                    operation, location, "#", before.get("schema"), after.get("schema"), True, frozenset()
                )

    def compare_request_body(self, operation: _Operation, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _resolve(self.base, old_op["requestBody"]) if "requestBody" in old_op else None
        new_body = _resolve(self.candidate, new_op["requestBody"]) if "requestBody" in new_op else None
        location = "request"
        if old_body is None and new_body is None:
            return
        if new_body is None:
            self.add(operation, location, "request_body_removed", True, "request body was removed")
        elif old_body is None:
            required = bool(new_body.get("required"))
            state = "required" if required else "optional"
            self.add(operation, location, "request_body_added", required, f"{state} request body was added")
        else:
            was_required, is_required = bool(old_body.get("required")), bool(new_body.get("required"))
            if is_required and not was_required:
                self.add(operation, location, "request_body_required", True, "request body is now required")
            elif was_required and not is_required:
                self.add(operation, location, "request_body_optional", False, "request body is no longer required")
            self.compare_content(operation, location, old_body.get("content"), new_body.get("content"), True)

    def compare_responses(self, operation: _Operation, old_op: Mapping, new_op: Mapping) -> None:
        # YAML loaders may produce integer status codes; normalise them.
        old = {str(status): node for status, node in _mapping(old_op.get("responses")).items()}
        new = {str(status): node for status, node in _mapping(new_op.get("responses")).items()}
        for status in sorted(old.keys() | new.keys()):
            location = f"response:{status}"
            if status not in new:
                self.add(operation, location, "response_removed", True, f"response {status} was removed")
            elif status not in old:
                self.add(operation, location, "response_added", False, f"response {status} was added")
            else:
                old_response = _resolve(self.base, old[status])
                new_response = _resolve(self.candidate, new[status])
                self.compare_content(
                    operation, location, old_response.get("content"), new_response.get("content"), False
                )

    def compare_content(
        self, operation: _Operation, prefix: str, old_content: object, new_content: object, request: bool
    ) -> None:
        old, new = _mapping(old_content), _mapping(new_content)
        for media_type in sorted(old.keys() | new.keys()):
            location = f"{prefix}:{media_type}"
            if media_type not in new:
                self.add(operation, location, "media_type_removed", True, f"{location} media type was removed")
            elif media_type not in old:
                self.add(operation, location, "media_type_added", False, f"{location} media type was added")
            else:
                self.compare_schema(
                    operation,
                    location,
                    "#",
                    _mapping(old[media_type]).get("schema"),
                    _mapping(new[media_type]).get("schema"),
                    request,
                    frozenset(),
                )

    def compare_schema(
        self,
        operation: _Operation,
        prefix: str,
        pointer: str,
        old_node: object,
        new_node: object,
        request: bool,
        active: frozenset[tuple[str | None, str | None]],
    ) -> None:
        if old_node is None or new_node is None:
            return
        refs = (_ref(old_node), _ref(new_node))
        if refs != (None, None):
            if refs in active:
                return
            active = active | {refs}
        old, new = _resolve(self.base, old_node), _resolve(self.candidate, new_node)
        location = prefix + pointer

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and _canonical(old_type) != _canonical(new_type):
            self.add(
                operation, location, "type_changed", True,
                f"{location} type changed from {_canonical(old_type)} to {_canonical(new_type)}",
            )

        self.compare_enum(operation, location, old, new)
        self.compare_properties(operation, prefix, pointer, old, new, request, active)

        if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
            self.compare_schema(
                operation, prefix, _child(pointer, "items"), old["items"], new["items"], request, active
            )

    def compare_enum(self, operation: _Operation, location: str, old: Mapping, new: Mapping) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        if old_enum is None:
            self.add(operation, location, "enum_narrowed", True, f"{location} is now restricted to an enum")
            return
        if new_enum is None:
            self.add(operation, location, "enum_widened", False, f"{location} is no longer restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if dropped := sorted(old_values - new_values):
            self.add(operation, location, "enum_narrowed", True, f"{location} enum dropped {', '.join(dropped)}")
        if added := sorted(new_values - old_values):
            self.add(operation, location, "enum_widened", False, f"{location} enum added {', '.join(added)}")

    def compare_properties(
        self,
        operation: _Operation,
        prefix: str,
        pointer: str,
        old: Mapping,
        new: Mapping,
        request: bool,
        active: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        side = "request" if request else "response"

        for name in sorted(old_properties.keys() - new_properties.keys()):
            location = prefix + _child(pointer, "properties", name)
            self.add(operation, location, "property_removed", True, f"{side} property {location} was removed")
        for name in sorted(new_properties.keys() - old_properties.keys()):
            location = prefix + _child(pointer, "properties", name)
            required = name in new_required
            state = "required" if required else "optional"
            self.add(
                operation, location, "property_added", request and required,
                f"{state} {side} property {location} was added",
            )
        for name in sorted(old_properties.keys() & new_properties.keys()):
            child = _child(pointer, "properties", name)
            location = prefix + child
            if name in new_required and name not in old_required:
                self.add(
                    operation, location, "property_required", request,
                    f"{side} property {location} is now required",
                )
            elif name in old_required and name not in new_required:
                self.add(
                    operation, location, "property_optional", not request,
                    f"{side} property {location} is no longer required",
                )
            self.compare_schema(
                operation, prefix, child, old_properties[name], new_properties[name], request, active
            )


def _sort_key(change: ChangeRecord) -> tuple[str, str, str, str, str]:
    return (change.path, change.method, change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location, kind
        and message, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a local ``$ref`` cannot be resolved or loops.
    """
    for label, spec in (("base", base), ("candidate", candidate)):
        if not isinstance(spec, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(spec).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
