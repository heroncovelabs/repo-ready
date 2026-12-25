"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`diff_openapi` walks a subset of an OpenAPI
document -- paths, HTTP methods, parameters, JSON request bodies and
response status codes with their schemas -- and returns a
:class:`DiffResult` holding one :class:`ChangeRecord` per difference plus a
``has_breaking_changes`` verdict suitable for a CI gate.

Whether a change is breaking depends only on its kind; see
:data:`CHANGE_KINDS`.  Schemas are compared recursively through
``properties`` and array ``items``, so nested fields are reported with a
dotted location such as ``body.address.zip`` (``[]`` marks array items).
Request schemas are judged from the client's point of view as a sender:
newly required fields break callers, new optional fields do not.  Response
schemas are judged as a receiver: removed properties break callers, added
ones do not.  An enum that loses values is breaking in either direction.

Local ``$ref`` pointers (``#/components/...``) are resolved; recursive
schemas are compared once per pair of references.  Records are sorted by
path, method, location and kind, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ChangeRecord",
    "DiffResult",
    "diff_openapi",
]

#: Every change kind mapped to whether it is breaking.
CHANGE_KINDS: dict[str, bool] = {
    "endpoint_removed": True,
    "endpoint_added": False,
    "method_removed": True,
    "method_added": False,
    "required_parameter_added": True,
    "optional_parameter_added": False,
    "parameter_became_required": True,
    "parameter_became_optional": False,
    "parameter_removed": False,
    "request_body_became_required": True,
    "required_field_added": True,
    "optional_field_added": False,
    "field_became_required": True,
    "field_became_optional": False,
    "field_removed": False,
    "response_removed": True,
    "response_added": False,
    "property_removed": True,
    "property_added": False,
    "property_became_optional": True,
    "property_became_required": False,
    "type_changed": True,
    "enum_narrowed": True,
    "enum_widened": False,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``""`` for path-level changes.
    ``location`` names the changed element within the operation, for example
    ``query parameter limit``, ``request application/json body.name`` or
    ``response 200 application/json body.items[].id``; it is ``""`` for
    endpoint and method changes.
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
class DiffResult:
    """Sorted change records and whether any of them is breaking."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)


Emit = Callable[[str, str, str], None]


class _Document:
    """An OpenAPI document with local ``$ref`` resolution."""

    def __init__(self, document: object, label: str) -> None:
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
        self.root = document
        self.label = label

    def resolve(self, node: object) -> tuple[object, str | None]:
        """Return the object ``node`` points to and the last ``$ref`` followed."""
        ref: str | None = None
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{self.label}: only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"{self.label}: circular $ref {ref!r}")
            seen.add(ref)
            node = self.root
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    raise ValueError(f"{self.label}: unresolved $ref {ref!r}")
                node = node[token]
        return node, ref

    def mapping(self, node: object, what: str) -> Mapping:
        node, _ = self.resolve(node)
        if node is None:
            return {}
        if not isinstance(node, Mapping):
            raise ValueError(f"{self.label}: {what} must be an object")
        return node

    def paths(self) -> Mapping:
        return self.mapping(self.root.get("paths"), "'paths'")

    def operations(self, item: Mapping, path: str) -> dict[str, Mapping]:
        return {
            method: self.mapping(item[method], f"operation {method} {path}")
            for method in HTTP_METHODS
            if method in item
        }

    def parameters(self, item: Mapping, operation: Mapping) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(location, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = self.mapping(entry, "parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(
                        f"{self.label}: parameter needs string 'name' and 'in': {dict(parameter)!r}"
                    )
                result[(location, name)] = location == "path" or parameter.get("required") is True
        return result

    def content(self, node: object, what: str) -> Mapping:
        return self.mapping(self.mapping(node, what).get("content"), f"{what} content")


def _compare_schema(
    base: _Document,
    candidate: _Document,
    old_node: object,
    new_node: object,
    where: str,
    is_request: bool,
    emit: Emit,
    seen: set[tuple[str, str]],
) -> None:
    old, old_ref = base.resolve(old_node)
    new, new_ref = candidate.resolve(new_node)
    if old_ref is not None and new_ref is not None:
        if (old_ref, new_ref) in seen:
            return
        seen = seen | {(old_ref, new_ref)}
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        return

    old_type, new_type = old.get("type"), new.get("type")
    if old_type is not None and new_type is not None and old_type != new_type:
        emit(where, "type_changed", f"type changed from {old_type!r} to {new_type!r}")
        return

    old_enum, new_enum = old.get("enum"), new.get("enum")
    if new_enum is not None and old_enum is None:
        emit(where, "enum_narrowed", f"now restricted to enum {sorted(map(repr, new_enum))}")
    elif old_enum is not None and new_enum is None:
        emit(where, "enum_widened", "enum restriction was removed")
    elif old_enum is not None and new_enum is not None:
        removed = sorted(repr(value) for value in old_enum if value not in new_enum)
        added = sorted(repr(value) for value in new_enum if value not in old_enum)
        if removed:
            emit(where, "enum_narrowed", f"enum values removed: {', '.join(removed)}")
        if added:
            emit(where, "enum_widened", f"enum values added: {', '.join(added)}")

    old_props = base.mapping(old.get("properties"), f"{where} properties")
    new_props = candidate.mapping(new.get("properties"), f"{where} properties")
    old_required = set(old.get("required") or ())
    new_required = set(new.get("required") or ())
    for name in sorted(set(old_props) | set(new_props)):
        field = f"{where}.{name}"
        was_required, is_required = name in old_required, name in new_required
        if name not in old_props:
            if not is_request:
                emit(field, "property_added", "response property was added")
            elif is_required:
                emit(field, "required_field_added", "new required request field")
            else:
                emit(field, "optional_field_added", "new optional request field")
            continue
        if name not in new_props:
            if is_request:
                emit(field, "field_removed", "request field was removed")
            else:
                emit(field, "property_removed", "response property was removed")
            continue
        if is_required and not was_required:
            kind = "field_became_required" if is_request else "property_became_required"
            emit(field, kind, "became required")
        elif was_required and not is_required:
            kind = "field_became_optional" if is_request else "property_became_optional"
            emit(field, kind, "became optional")
        _compare_schema(
            base, candidate, old_props[name], new_props[name], field, is_request, emit, seen
        )

    if "items" in old and "items" in new:
        _compare_schema(
            base, candidate, old["items"], new["items"], f"{where}[]", is_request, emit, seen
        )


def _compare_content(
    base: _Document,
    candidate: _Document,
    old_content: Mapping,
    new_content: Mapping,
    prefix: str,
    is_request: bool,
    emit: Emit,
) -> None:
    for media_type in sorted(set(old_content) & set(new_content)):
        old_media = base.mapping(old_content[media_type], f"{prefix} {media_type}")
        new_media = candidate.mapping(new_content[media_type], f"{prefix} {media_type}")
        _compare_schema(
            base, candidate, old_media.get("schema"), new_media.get("schema"),
            f"{prefix} {media_type} body", is_request, emit, set(),
        )


def _compare_operation(
    base: _Document,
    candidate: _Document,
    old_item: Mapping,
    new_item: Mapping,
    old_op: Mapping,
    new_op: Mapping,
    emit: Emit,
) -> None:
    old_params = base.parameters(old_item, old_op)
    new_params = candidate.parameters(new_item, new_op)
    for location, name in sorted(set(old_params) | set(new_params)):
        where = f"{location} parameter {name}"
        if (location, name) not in old_params:
            if new_params[(location, name)]:
                emit(where, "required_parameter_added", "new required parameter")
            else:
                emit(where, "optional_parameter_added", "new optional parameter")
        elif (location, name) not in new_params:
            emit(where, "parameter_removed", "parameter was removed")
        elif new_params[(location, name)] and not old_params[(location, name)]:
            emit(where, "parameter_became_required", "parameter became required")
        elif old_params[(location, name)] and not new_params[(location, name)]:
            emit(where, "parameter_became_optional", "parameter became optional")

    old_body = base.mapping(old_op.get("requestBody"), "requestBody")
    new_body = candidate.mapping(new_op.get("requestBody"), "requestBody")
    if new_body.get("required") is True and old_body.get("required") is not True:
        emit("request", "request_body_became_required", "request body became required")
    _compare_content(
        base, candidate,
        base.content(old_body, "requestBody"), candidate.content(new_body, "requestBody"),
        "request", True, emit,
    )

    old_responses = base.mapping(old_op.get("responses"), "responses")
    new_responses = candidate.mapping(new_op.get("responses"), "responses")
    for status in sorted(set(map(str, old_responses)) | set(map(str, new_responses))):
        old_response = old_responses.get(status, old_responses.get(_as_int(status)))
        new_response = new_responses.get(status, new_responses.get(_as_int(status)))
        where = f"response {status}"
        if new_response is None:
            emit(where, "response_removed", f"response status {status} was removed")
        elif old_response is None:
            emit(where, "response_added", f"response status {status} was added")
        else:
            _compare_content(
                base, candidate,
                base.content(old_response, where), candidate.content(new_response, where),
                where, False, emit,
            )


def _as_int(status: str) -> int | None:
    return int(status) if status.isdigit() else None


def diff_openapi(base: object, candidate: object) -> DiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from ``json.load``).
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is true when
        any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of a document that is compared is malformed,
            or a ``$ref`` is not local or cannot be resolved.
    """
    old_doc = _Document(base, "base")
    new_doc = _Document(candidate, "candidate")
    old_paths, new_paths = old_doc.paths(), new_doc.paths()
    changes: list[ChangeRecord] = []

    def recorder(path: str, method: str) -> Emit:
        def emit(location: str, kind: str, detail: str) -> None:
            target = " ".join(part for part in (method.upper(), path, location) if part)
            changes.append(
                ChangeRecord(path, method, location, kind, CHANGE_KINDS[kind], f"{target}: {detail}")
            )

        return emit

    for path in sorted(set(old_paths) | set(new_paths)):
        emit = recorder(path, "")
        if path not in new_paths:
            emit("", "endpoint_removed", "endpoint was removed")
            continue
        if path not in old_paths:
            emit("", "endpoint_added", "endpoint was added")
            continue
        old_item = old_doc.mapping(old_paths[path], f"path item {path}")
        new_item = new_doc.mapping(new_paths[path], f"path item {path}")
        old_ops = old_doc.operations(old_item, path)
        new_ops = new_doc.operations(new_item, path)
        for method in HTTP_METHODS:
            emit = recorder(path, method)
            if method in old_ops and method not in new_ops:
                emit("", "method_removed", "method was removed")
            elif method in new_ops and method not in old_ops:
                emit("", "method_added", "method was added")
            elif method in old_ops:
                _compare_operation(
                    old_doc, new_doc, old_item, new_item, old_ops[method], new_ops[method], emit
                )

    ordered = tuple(sorted(changes))
    return DiffResult(ordered, any(change.breaking for change in ordered))
