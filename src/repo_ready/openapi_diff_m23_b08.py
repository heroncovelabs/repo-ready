"""Compare two OpenAPI 3.x documents and classify the API changes between them.

Pure standard library.  :func:`compare_openapi` takes the ``base`` and
``candidate`` documents as dicts and returns an :class:`OpenApiDiff` holding
every detected change and the ``has_breaking_changes`` gate verdict.

Breaking kinds:

``endpoint_removed``
    A path and HTTP method that ``candidate`` no longer declares.
``required_parameter_added``
    A new required parameter, or an optional one that became required.
``request_body_required``
    A request body that is required now and was optional or absent.
``request_field_required``
    A request schema field that is newly listed in ``required``.
``enum_narrowed``
    An enum that lost values, or was added where any value was allowed.
    It applies to parameters, request bodies and responses alike.
``request_media_type_removed`` / ``response_media_type_removed``
    A content type that is no longer declared.
``response_property_removed``
    A response schema property that was removed.
``response_status_removed``
    A response status code that was removed.

Non-breaking kinds: ``endpoint_added``, ``optional_parameter_added``,
``parameter_removed``, ``request_body_added`` (optional),
``request_body_removed``, ``request_field_added`` (optional),
``request_property_removed``, ``request_media_type_added``,
``response_media_type_added``, ``response_property_added``,
``response_status_added`` and ``enum_widened``.

Supported subset: local ``$ref`` pointers, ``allOf``, ``properties``,
``required``, ``enum``, ``items`` and object-valued ``additionalProperties``,
for parameter schemas and ``content`` schemas.  Other keywords (``type``,
``oneOf``, ``anyOf`` and so on) are not compared.  Paths are matched by their
exact key.

Two rules depend on each document's ``openapi`` version.  In 3.0, keywords
beside a schema ``$ref`` are ignored, and a ``readOnly`` property listed in
``required`` is not required in requests.  Otherwise (3.1, or no version)
keywords beside a schema ``$ref`` apply together with the referenced schema,
and ``required`` is taken as written.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class OpenApiChange:
    """One change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method.  ``location`` says where in the
    operation the change is, for example ``parameter.query.limit`` or
    ``response[200].body[application/json].items[].id``; it is empty for
    changes to the endpoint itself.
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
class OpenApiDiff:
    """The sorted changes and the gate verdict of one comparison."""

    changes: tuple[OpenApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(node: object, label: str) -> Mapping:
    """Return ``node`` as a mapping, treating ``None`` as empty."""
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


def _array(node: object, label: str) -> list:
    """Return ``node`` as a list, treating ``None`` as empty."""
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{label} must be an array, got {type(node).__name__}")
    return node


def _is_openapi_30(document: Mapping) -> bool:
    return str(document.get("openapi", "")).startswith("3.0")


def _follow(document: Mapping, ref: str, label: str) -> object:
    """Return what the local pointer ``ref`` names, one hop only."""
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"{label}: unresolved $ref {ref!r}")
        node = node[token]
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
        node = _follow(document, ref, label)
    return _mapping(node, label)


def _fragments(document: Mapping, schemas: list, label: str) -> list[Mapping]:
    """Expand ``$ref`` and ``allOf`` into the schema parts that all apply."""
    pending = list(schemas)
    found: list[Mapping] = []
    seen: set[int] = set()
    while pending:
        node = pending.pop(0)
        schema = _resolve(document, node, label)  # also rejects bad or circular refs
        keep_siblings = (
            isinstance(node, Mapping) and "$ref" in node and not _is_openapi_30(document)
        )
        if keep_siblings:
            schema = node
        if id(schema) not in seen:
            seen.add(id(schema))
            found.append(schema)
            pending.extend(_array(schema.get("allOf"), f"{label}: 'allOf'"))
            if keep_siblings:
                pending.append(_follow(document, node["$ref"], label))
    return found


def _properties(fragments: list[Mapping], label: str) -> dict[str, list]:
    result: dict[str, list] = {}
    for fragment in fragments:
        declared = _mapping(fragment.get("properties"), f"{label}: 'properties'")
        for name, schema in declared.items():
            result.setdefault(str(name), []).append(schema)
    return result


def _required(fragments: list[Mapping], label: str) -> set[str]:
    return {
        str(name)
        for fragment in fragments
        for name in _array(fragment.get("required"), f"{label}: 'required'")
    }


def _request_required(document: Mapping, fragments: list[Mapping], label: str) -> set[str]:
    """Return the names a request must send; 3.0 exempts ``readOnly`` ones."""
    required = _required(fragments, label)
    if not _is_openapi_30(document):
        return required
    properties = _properties(fragments, label)
    return {
        name
        for name in required
        if not any(
            part.get("readOnly") is True
            for part in _fragments(document, properties.get(name, []), f"{label}.{name}")
        )
    }


def _enum(fragments: list[Mapping], label: str) -> set[str] | None:
    """Return the allowed values as JSON text, or ``None`` when unrestricted."""
    allowed: set[str] | None = None
    for fragment in fragments:
        if "enum" in fragment:
            values = {
                json.dumps(value, sort_keys=True, default=str)
                for value in _array(fragment["enum"], f"{label}: 'enum'")
            }
            allowed = values if allowed is None else allowed & values
    return allowed


class _Comparison:
    """Collects the changes found between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, location: str, breaking: bool, detail: str = "") -> None:
        subject = f"{self.method.upper()} {self.path}"
        if location:
            subject = f"{subject} {location}"
        message = f"{subject}: {kind.replace('_', ' ')}"
        if detail:
            message = f"{message} ({detail})"
        self.changes.append(
            OpenApiChange(kind, self.path, self.method, location, breaking, message)
        )

    def operations(self, document: Mapping, label: str) -> dict[tuple[str, str], tuple]:
        """Map ``(path, method)`` to ``(path item, operation)``."""
        result: dict[tuple[str, str], tuple] = {}
        for path, node in _mapping(document.get("paths"), f"{label}: 'paths'").items():
            if str(path).startswith("x-"):
                continue
            item = _resolve(document, node, f"{label} {path}")
            for method in HTTP_METHODS:
                if item.get(method) is not None:
                    operation = _mapping(item[method], f"{label} {method} {path}")
                    result[(str(path), method)] = (item, operation)
        return result

    def run(self) -> None:
        old = self.operations(self.base, "base")
        new = self.operations(self.candidate, "candidate")
        for key in sorted(old.keys() | new.keys()):
            self.path, self.method = key
            if key not in new:
                self.add("endpoint_removed", "", True)
            elif key not in old:
                self.add("endpoint_added", "", False)
            else:
                self.parameters(old[key], new[key])
                self.request_body(old[key][1], new[key][1])
                self.responses(old[key][1], new[key][1])

    def effective_parameters(
        self, document: Mapping, operation: tuple, label: str
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to each parameter, operation level overriding path."""
        result: dict[tuple[str, str], Mapping] = {}
        for owner in operation:
            for entry in _array(owner.get("parameters"), f"{label}: 'parameters'"):
                parameter = _resolve(document, entry, label)
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                result[(location, name)] = parameter
        return result

    def parameters(self, old_operation: tuple, new_operation: tuple) -> None:
        old = self.effective_parameters(self.base, old_operation, "base")
        new = self.effective_parameters(self.candidate, new_operation, "candidate")
        for key in sorted(old.keys() | new.keys()):
            location, name = key
            where = f"parameter.{location}.{name}"
            if key not in new:
                self.add("parameter_removed", where, False)
                continue
            required = location == "path" or new[key].get("required") is True
            was_required = key in old and (
                location == "path" or old[key].get("required") is True
            )
            if required and not was_required:
                self.add("required_parameter_added", where, True)
            elif key not in old:
                self.add("optional_parameter_added", where, False)
            if key in old:
                self.schema(
                    [old[key].get("schema")], [new[key].get("schema")], where, True, set()
                )
                self.content(old[key], new[key], where, True)

    def request_body(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old = _resolve(self.base, old_operation.get("requestBody"), "base requestBody")
        new = _resolve(
            self.candidate, new_operation.get("requestBody"), "candidate requestBody"
        )
        where = "request.body"
        if new.get("required") is True and old.get("required") is not True:
            self.add("request_body_required", where, True)
        elif new and not old:
            self.add("request_body_added", where, False)
        elif old and not new:
            self.add("request_body_removed", where, False)
        if old and new:
            self.content(old, new, where, True)

    def responses(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old, new = (
            {
                str(status): response
                for status, response in _mapping(
                    operation.get("responses"), f"{label}: 'responses'"
                ).items()
                if not str(status).startswith("x-")
            }
            for operation, label in ((old_operation, "base"), (new_operation, "candidate"))
        )
        for status in sorted(old.keys() | new.keys()):
            where = f"response[{status}]"
            if status not in new:
                self.add("response_status_removed", where, True)
            elif status not in old:
                self.add("response_status_added", where, False)
            else:
                self.content(
                    _resolve(self.base, old[status], f"base {where}"),
                    _resolve(self.candidate, new[status], f"candidate {where}"),
                    f"{where}.body",
                    False,
                )

    def content(self, old_owner: Mapping, new_owner: Mapping, where: str, request: bool) -> None:
        old = _mapping(old_owner.get("content"), f"base {where}: 'content'")
        new = _mapping(new_owner.get("content"), f"candidate {where}: 'content'")
        side = "request" if request else "response"
        for media in sorted(old.keys() | new.keys()):
            location = f"{where}[{media}]"
            if media not in new:
                self.add(f"{side}_media_type_removed", location, True)
            elif media not in old:
                self.add(f"{side}_media_type_added", location, False)
            else:
                old_media = _mapping(old[media], f"base {location}")
                new_media = _mapping(new[media], f"candidate {location}")
                self.schema(
                    [old_media.get("schema")],
                    [new_media.get("schema")],
                    location,
                    request,
                    set(),
                )

    def schema(
        self, old_schemas: list, new_schemas: list, where: str, request: bool, active: set
    ) -> None:
        """Compare two schemas, each given as the list of parts that all apply."""
        old = _fragments(self.base, old_schemas, f"base {where}")
        new = _fragments(self.candidate, new_schemas, f"candidate {where}")
        # A recursive schema reaches the same pair again below itself.
        pair = (tuple(map(id, old)), tuple(map(id, new)))
        if pair in active:
            return
        active.add(pair)

        old_enum = _enum(old, f"base {where}")
        new_enum = _enum(new, f"candidate {where}")
        if new_enum is not None and (old_enum is None or old_enum - new_enum):
            removed = "" if old_enum is None else ", ".join(sorted(old_enum - new_enum))
            detail = f"removed {removed}" if removed else "enum added"
            self.add("enum_narrowed", where, True, detail)
        elif old_enum is not None and (new_enum is None or new_enum - old_enum):
            self.add("enum_widened", where, False)

        old_properties = _properties(old, f"base {where}")
        new_properties = _properties(new, f"candidate {where}")
        newly_required: set[str] = set()
        if request:
            newly_required = _request_required(
                self.candidate, new, f"candidate {where}"
            ) - _request_required(self.base, old, f"base {where}")
        for name in sorted(newly_required):
            self.add("request_field_required", f"{where}.{name}", True)
        side = "request" if request else "response"
        for name in sorted(old_properties.keys() | new_properties.keys()):
            location = f"{where}.{name}"
            if name not in new_properties:
                self.add(f"{side}_property_removed", location, not request)
            elif name not in old_properties:
                if name not in newly_required:
                    kind = "request_field_added" if request else "response_property_added"
                    self.add(kind, location, False)
            else:
                self.schema(
                    old_properties[name], new_properties[name], location, request, active
                )

        for keyword, suffix in (("items", "[]"), ("additionalProperties", ".*")):
            old_child = [part[keyword] for part in old if isinstance(part.get(keyword), Mapping)]
            new_child = [part[keyword] for part in new if isinstance(part.get(keyword), Mapping)]
            if old_child or new_child:
                self.schema(old_child, new_child, f"{where}{suffix}", request, active)

        active.discard(pair)


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The sorted change records; ``has_breaking_changes`` is ``True`` when
        at least one of them is breaking.

    Raises:
        TypeError: When a document is not a dict (mapping).
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a dict, got {type(document).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.run()
    changes = tuple(sorted(comparison.changes, key=_sort_key))
    return OpenApiDiff(changes, any(change.breaking for change in changes))
