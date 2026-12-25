"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON request body schemas and response
status codes with their schemas -- and returns an :class:`OpenApiDiff` whose
``changes`` are sorted :class:`ApiChange` records and whose
``has_breaking_changes`` is the gate verdict.

Breaking changes:

* a path or an operation is removed;
* a parameter is newly required (added as required, or optional before);
* a request schema field is newly required, removed, or changes type;
* an enum loses values, in a request or a response schema;
* a response status code is removed;
* a response schema property is removed or changes type.

Non-breaking changes: added paths, operations and status codes, added
optional parameters and request fields, added response properties, widened
enums and removed optional parameters.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved; a schema that
refers back to itself is compared only once along each branch.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is ``None`` for path-level changes.  ``target`` names what
    changed inside the operation, e.g. ``"parameter query:limit"`` or
    ``"request application/json $.user.name"``; it is ``""`` for path and
    operation changes.
    """

    path: str
    method: str | None
    target: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


_Emit = Callable[[str, str, str, str], None]


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _operations(item: Mapping) -> dict[str, Mapping]:
    return {
        method: item[method]
        for method in HTTP_METHODS
        if isinstance(item.get(method), Mapping)
    }


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[str, bool]:
    """Map ``"location:name"`` of each effective parameter to whether it is required."""
    result: dict[str, bool] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared or ():
            parameter = _mapping(_resolve(document, entry))
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                required = location == "path" or parameter.get("required") is True
                result[f"{location}:{name}"] = required
    return result


def _schemas(document: Mapping, content: object) -> dict[str, object]:
    """Map each media type of a ``content`` object to its resolved schema."""
    return {
        media_type: _resolve(document, _mapping(media).get("schema"))
        for media_type, media in _mapping(content).items()
    }


class _SchemaDiff:
    """Compare a base and a candidate schema, in request or response direction."""

    def __init__(self, base_doc: Mapping, cand_doc: Mapping, request: bool, emit: _Emit):
        self.base_doc = base_doc
        self.cand_doc = cand_doc
        self.request = request
        self.emit = emit

    def compare(self, base: object, cand: object, pointer: str, seen: frozenset) -> None:
        base = _mapping(_resolve(self.base_doc, base))
        cand = _mapping(_resolve(self.cand_doc, cand))
        key = (id(base), id(cand))
        if key in seen:
            return
        seen = seen | {key}

        if "type" in base and "type" in cand and base["type"] != cand["type"]:
            self.emit(
                pointer, "type_changed", BREAKING,
                f"type changed from {base['type']!r} to {cand['type']!r}",
            )
            return
        self._compare_enum(base, cand, pointer)
        self._compare_properties(base, cand, pointer, seen)
        if "items" in base and "items" in cand:
            self.compare(base["items"], cand["items"], f"{pointer}[]", seen)

    def _compare_enum(self, base: Mapping, cand: Mapping, pointer: str) -> None:
        if not isinstance(base.get("enum"), list):
            return
        if not isinstance(cand.get("enum"), list):
            return
        removed = sorted(map(repr, (v for v in base["enum"] if v not in cand["enum"])))
        added = sorted(map(repr, (v for v in cand["enum"] if v not in base["enum"])))
        if removed:
            self.emit(
                pointer, "enum_narrowed", BREAKING,
                f"enum values removed: {', '.join(removed)}",
            )
        if added:
            self.emit(
                pointer, "enum_widened", NON_BREAKING,
                f"enum values added: {', '.join(added)}",
            )

    def _compare_properties(
        self, base: Mapping, cand: Mapping, pointer: str, seen: frozenset
    ) -> None:
        base_props = _mapping(base.get("properties"))
        cand_props = _mapping(cand.get("properties"))
        base_required = set(base.get("required") or ())
        cand_required = set(cand.get("required") or ())
        side = "request" if self.request else "response"

        for name in sorted(base_props.keys() - cand_props.keys()):
            self.emit(
                f"{pointer}.{name}", f"{side}_property_removed", BREAKING,
                f"{side} property {name!r} was removed",
            )
        for name in sorted(cand_props.keys() - base_props.keys()):
            if self.request and name in cand_required:
                self.emit(
                    f"{pointer}.{name}", "request_property_required_added", BREAKING,
                    f"required request property {name!r} was added",
                )
            else:
                self.emit(
                    f"{pointer}.{name}", f"{side}_property_added", NON_BREAKING,
                    f"optional {side} property {name!r} was added",
                )
        for name in sorted(base_props.keys() & cand_props.keys()):
            child = f"{pointer}.{name}"
            if self.request and name in cand_required and name not in base_required:
                self.emit(
                    child, "request_property_became_required", BREAKING,
                    f"request property {name!r} is now required",
                )
            self.compare(base_props[name], cand_props[name], child, seen)


def _sort_key(change: ApiChange) -> tuple:
    method = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method, change.target, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current, published document.
        candidate: The proposed document.

    Returns:
        The changes sorted by path, method (in :data:`HTTP_METHODS` order),
        target and kind, with the ``has_breaking_changes`` verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")

    changes: list[ApiChange] = []
    base_paths = _mapping(base.get("paths"))
    cand_paths = _mapping(candidate.get("paths"))

    for path in sorted(base_paths.keys() - cand_paths.keys()):
        changes.append(
            ApiChange(path, None, "", "path_removed", BREAKING, f"path {path} was removed")
        )
    for path in sorted(cand_paths.keys() - base_paths.keys()):
        changes.append(
            ApiChange(path, None, "", "path_added", NON_BREAKING, f"path {path} was added")
        )

    for path in sorted(base_paths.keys() & cand_paths.keys()):
        base_item = _mapping(_resolve(base, base_paths[path]))
        cand_item = _mapping(_resolve(candidate, cand_paths[path]))
        base_ops = _operations(base_item)
        cand_ops = _operations(cand_item)

        for method in base_ops.keys() - cand_ops.keys():
            changes.append(
                ApiChange(
                    path, method, "", "operation_removed", BREAKING,
                    f"operation {method.upper()} {path} was removed",
                )
            )
        for method in cand_ops.keys() - base_ops.keys():
            changes.append(
                ApiChange(
                    path, method, "", "operation_added", NON_BREAKING,
                    f"operation {method.upper()} {path} was added",
                )
            )

        for method in base_ops.keys() & cand_ops.keys():

            def emit(target: str, kind: str, severity: str, message: str) -> None:
                changes.append(ApiChange(path, method, target, kind, severity, message))

            _diff_operation(
                base, candidate, base_item, cand_item,
                base_ops[method], cand_ops[method], emit,
            )

    return OpenApiDiff(tuple(sorted(changes, key=_sort_key)))


def _diff_operation(
    base_doc: Mapping,
    cand_doc: Mapping,
    base_item: Mapping,
    cand_item: Mapping,
    base_op: Mapping,
    cand_op: Mapping,
    emit: _Emit,
) -> None:
    base_params = _parameters(base_doc, base_item, base_op)
    cand_params = _parameters(cand_doc, cand_item, cand_op)
    for param, required in cand_params.items():
        target = f"parameter {param}"
        if param not in base_params:
            if required:
                emit(target, "required_parameter_added", BREAKING,
                     f"required parameter {param} was added")
            else:
                emit(target, "optional_parameter_added", NON_BREAKING,
                     f"optional parameter {param} was added")
        elif required and not base_params[param]:
            emit(target, "parameter_became_required", BREAKING,
                 f"parameter {param} is now required")
    for param in base_params.keys() - cand_params.keys():
        emit(f"parameter {param}", "parameter_removed", NON_BREAKING,
             f"parameter {param} was removed")

    request = _SchemaDiff(base_doc, cand_doc, True, emit)
    base_body = _mapping(_resolve(base_doc, base_op.get("requestBody")))
    cand_body = _mapping(_resolve(cand_doc, cand_op.get("requestBody")))
    base_request = _schemas(base_doc, base_body.get("content"))
    cand_request = _schemas(cand_doc, cand_body.get("content"))
    for media_type in base_request.keys() & cand_request.keys():
        request.compare(
            base_request[media_type], cand_request[media_type],
            f"request {media_type} $", frozenset(),
        )

    response = _SchemaDiff(base_doc, cand_doc, False, emit)
    base_responses = _mapping(base_op.get("responses"))
    cand_responses = _mapping(cand_op.get("responses"))
    for status in base_responses.keys() - cand_responses.keys():
        emit(f"response {status}", "response_status_removed", BREAKING,
             f"response status {status} was removed")
    for status in cand_responses.keys() - base_responses.keys():
        emit(f"response {status}", "response_status_added", NON_BREAKING,
             f"response status {status} was added")
    for status in base_responses.keys() & cand_responses.keys():
        base_content = _mapping(_resolve(base_doc, base_responses[status])).get("content")
        cand_content = _mapping(_resolve(cand_doc, cand_responses[status])).get("content")
        base_schemas = _schemas(base_doc, base_content)
        cand_schemas = _schemas(cand_doc, cand_content)
        for media_type in base_schemas.keys() & cand_schemas.keys():
            response.compare(
                base_schemas[media_type], cand_schemas[media_type],
                f"response {status} {media_type} $", frozenset(),
            )
