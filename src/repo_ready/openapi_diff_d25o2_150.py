"""Classify the changes between two OpenAPI 3.x documents as breaking or not.

Pure standard library.  :func:`compare_openapi` compares a ``base`` and a
``candidate`` document, both already parsed into dicts.  Breaking kinds:

``path_removed``, ``operation_removed``
    A removed endpoint.  A removed path is reported once, not per operation.
``required_parameter_added``, ``required_request_body_added``,
``required_request_field_added``
    Input that a client must now send and did not have to before.
``enum_narrowed``
    A parameter, request or response schema no longer allows some enum value,
    or gained an ``enum`` where it had none.
``response_status_removed``, ``response_property_removed``
    Output that a client can no longer rely on.

Non-breaking kinds are ``path_added``, ``operation_added``,
``optional_parameter_added``, ``optional_request_body_added``,
``optional_request_field_added``, ``response_status_added`` and
``response_property_added``.  Other differences are not reported.

The supported schema subset is ``properties``, ``required``, ``enum``,
``items``, ``additionalProperties``, ``allOf``, ``readOnly`` (ignored in
requests), ``writeOnly`` (ignored in responses) and local ``$ref``.  Request
media types are compared when both documents declare them.  ``oneOf``,
``anyOf`` and parameter ``content`` are not compared.

Field names are dotted paths; ``[]`` marks array items and ``*`` marks
additional properties.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "OpenApiChange", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class OpenApiChange:
    """One change between two OpenAPI documents.

    ``location`` is a parameter's ``in`` value, ``"body"`` for the request
    body or ``"response"``.  Attributes that do not apply are ``None``.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None = None
    location: str | None = None
    status: str | None = None
    media_type: str | None = None
    field: str | None = None
    message: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes and the gate verdict."""

    changes: tuple[OpenApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object, what: str) -> Mapping:
    """Return ``node`` as a mapping, treating ``None`` as empty."""
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{what} must be an object, got {type(node).__name__}")
    return node


def _array(node: object, what: str) -> list:
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{what} must be an array, got {type(node).__name__}")
    return node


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


def _object(document: Mapping, node: object, what: str) -> Mapping:
    return _mapping(_resolve(document, node), what)


def _enum_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=repr)


@dataclass
class _Schema:
    """A schema with its ``$ref`` and ``allOf`` parts merged."""

    ids: frozenset[int]
    properties: dict[str, object]
    required: set[str]
    enum: set[str] | None
    items: object
    additional: object
    read_only: bool
    write_only: bool


def _combine(schemas: list[object]) -> object:
    if not schemas:
        return None
    return schemas[0] if len(schemas) == 1 else {"allOf": schemas}


def _flatten(document: Mapping, node: object) -> _Schema:
    pending = [node]
    seen: set[int] = set()
    ids: set[int] = set()
    properties: dict[str, list[object]] = {}
    required: set[str] = set()
    enum: set[str] | None = None
    items: list[object] = []
    additional: list[object] = []
    read_only = write_only = False
    while pending:
        raw = _resolve(document, pending.pop(0))
        # OpenAPI 3.1 allows boolean schemas, which declare no fields.
        part = {} if isinstance(raw, bool) else _mapping(raw, "schema")
        if id(part) in seen:
            continue
        seen.add(id(part))
        # Pure ``allOf`` wrappers are left out so that recursion is detected.
        if set(part) != {"allOf"}:
            ids.add(id(part))
        pending.extend(_array(part.get("allOf"), "'allOf'"))
        for name, child in _mapping(part.get("properties"), "'properties'").items():
            properties.setdefault(name, []).append(child)
        for name in _array(part.get("required"), "'required'"):
            if not isinstance(name, str):
                raise ValueError(f"'required' entries must be strings, got {name!r}")
            required.add(name)
        if "enum" in part:
            values = {_enum_key(value) for value in _array(part["enum"], "'enum'")}
            enum = values if enum is None else enum & values
        if part.get("items") is not None:
            items.append(part["items"])
        if isinstance(part.get("additionalProperties"), Mapping):
            additional.append(part["additionalProperties"])
        read_only = read_only or part.get("readOnly") is True
        write_only = write_only or part.get("writeOnly") is True
    return _Schema(
        frozenset(ids),
        {name: _combine(children) for name, children in properties.items()},
        required,
        enum,
        _combine(items),
        _combine(additional),
        read_only,
        write_only,
    )


class _Comparison:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: set[OpenApiChange] = set()

    def add(
        self,
        kind: str,
        breaking: bool,
        path: str,
        method: str | None = None,
        location: str | None = None,
        status: str | None = None,
        media_type: str | None = None,
        field: str | None = None,
    ) -> None:
        subject = f"{method.upper()} {path}" if method else path
        details = (
            ("location", location),
            ("status", status),
            ("media type", media_type),
            ("field", field),
        )
        suffix = "".join(f", {label} {value}" for label, value in details if value is not None)
        message = f"{kind.replace('_', ' ')}: {subject}{suffix}"
        self.changes.add(
            OpenApiChange(
                kind, breaking, path, method, location, status, media_type, field, message
            )
        )

    def schema(
        self,
        old_node: object,
        new_node: object,
        where: dict[str, str | None],
        field: str,
        active: frozenset = frozenset(),
    ) -> None:
        old = _flatten(self.base, old_node)
        new = _flatten(self.candidate, new_node)
        key = (old.ids, new.ids)
        if key in active:
            return
        active = active | {key}
        response = where["location"] == "response"

        if new.enum is not None and (old.enum is None or old.enum - new.enum):
            self.add("enum_narrowed", True, **where, field=field or None)

        prefix = f"{field}." if field else ""
        for name in sorted(set(old.properties) | set(new.properties) | new.required):
            child = f"{prefix}{name}"
            old_child = _flatten(self.base, old.properties.get(name))
            new_child = _flatten(self.candidate, new.properties.get(name))
            # Visibility is judged per document: a property can gain or lose it.
            old_hidden = old_child.write_only if response else old_child.read_only
            new_hidden = new_child.write_only if response else new_child.read_only
            existed = name in old.properties and not old_hidden
            exists = name in new.properties and not new_hidden
            required = not response and name in new.required and not new_hidden
            was_required = name in old.required and not old_hidden
            if required and not was_required:
                self.add("required_request_field_added", True, **where, field=child)
            elif exists and not existed:
                kind = "response_property_added" if response else "optional_request_field_added"
                if not required:
                    self.add(kind, False, **where, field=child)
            if response and existed and not exists:
                self.add("response_property_removed", True, **where, field=child)
            if existed and exists:
                self.schema(old.properties[name], new.properties[name], where, child, active)

        # A dropped response schema still has to report the properties it loses.
        for old_child_node, new_child_node, child in (
            (old.items, new.items, f"{field}[]"),
            (old.additional, new.additional, f"{prefix}*"),
        ):
            if old_child_node is not None and (response or new_child_node is not None):
                self.schema(old_child_node, new_child_node, where, child, active)

    def parameters(self, document: Mapping, *declared: object) -> dict:
        """Map ``(in, name)`` to parameters; later lists override earlier ones."""
        result: dict[tuple[str, str], Mapping] = {}
        for entries in declared:
            for entry in _array(entries, "'parameters'"):
                parameter = _object(document, entry, "parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
                result[(location, name)] = parameter
        return result

    def operation(
        self, path: str, method: str, old_item: Mapping, new_item: Mapping
    ) -> None:
        old = _mapping(old_item[method], "operation")
        new = _mapping(new_item[method], "operation")

        old_parameters = self.parameters(
            self.base, old_item.get("parameters"), old.get("parameters")
        )
        new_parameters = self.parameters(
            self.candidate, new_item.get("parameters"), new.get("parameters")
        )
        for (location, name), parameter in new_parameters.items():
            previous = old_parameters.get((location, name))
            required = location == "path" or parameter.get("required") is True
            was_required = previous is not None and (
                location == "path" or previous.get("required") is True
            )
            if required and not was_required:
                self.add("required_parameter_added", True, path, method, location, field=name)
            elif previous is None:
                self.add("optional_parameter_added", False, path, method, location, field=name)
            if previous is not None:
                where = {
                    "path": path, "method": method, "location": location,
                    "status": None, "media_type": None,
                }
                self.schema(previous.get("schema"), parameter.get("schema"), where, name)

        self.request_body(path, method, old.get("requestBody"), new.get("requestBody"))
        self.responses(path, method, old.get("responses"), new.get("responses"))

    def request_body(self, path: str, method: str, old_node: object, new_node: object) -> None:
        old = _object(self.base, old_node, "requestBody")
        new = _object(self.candidate, new_node, "requestBody")
        if new.get("required") is True and old.get("required") is not True:
            self.add("required_request_body_added", True, path, method, "body")
        elif new_node is not None and old_node is None:
            self.add("optional_request_body_added", False, path, method, "body")
        old_content = _mapping(old.get("content"), "'content'")
        new_content = _mapping(new.get("content"), "'content'")
        for media_type in sorted(set(old_content) & set(new_content)):
            where = {
                "path": path, "method": method, "location": "body",
                "status": None, "media_type": media_type,
            }
            self.schema(
                _mapping(old_content[media_type], "media type").get("schema"),
                _mapping(new_content[media_type], "media type").get("schema"),
                where,
                "",
            )

    def responses(self, path: str, method: str, old_node: object, new_node: object) -> None:
        old, new = (
            {
                str(status): response
                for status, response in _mapping(node, "'responses'").items()
                if not str(status).startswith("x-")
            }
            for node in (old_node, new_node)
        )
        for status in set(new) - set(old):
            self.add("response_status_added", False, path, method, "response", status)
        for status, old_response in old.items():
            if status not in new:
                self.add("response_status_removed", True, path, method, "response", status)
                continue
            old_content = _mapping(
                _object(self.base, old_response, "response").get("content"), "'content'"
            )
            new_content = _mapping(
                _object(self.candidate, new[status], "response").get("content"), "'content'"
            )
            for media_type, media in old_content.items():
                where = {
                    "path": path, "method": method, "location": "response",
                    "status": status, "media_type": media_type,
                }
                self.schema(
                    _mapping(media, "media type").get("schema"),
                    _mapping(new_content.get(media_type), "media type").get("schema"),
                    where,
                    "",
                )


def _paths(document: object, label: str) -> dict[str, Mapping]:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a dict, got {type(document).__name__}")
    paths = _mapping(document.get("paths"), f"{label} 'paths'")
    return {
        path: _object(document, item, f"{label} path item {path!r}")
        for path, item in paths.items()
        if not str(path).startswith("x-")
    }


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location or "",
        change.status or "",
        change.media_type or "",
        change.field or "",
        change.kind,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a dict.
        candidate: The proposed document, as a dict.

    Returns:
        The changes sorted by path, method (in :data:`HTTP_METHODS` order),
        location, status, media type, field and kind, with
        ``has_breaking_changes`` true when any of them is breaking.

    Raises:
        TypeError: When a document is not a dict.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    old_paths = _paths(base, "base")
    new_paths = _paths(candidate, "candidate")
    comparison = _Comparison(base, candidate)

    for path in set(new_paths) - set(old_paths):
        comparison.add("path_added", False, path)
    for path, old_item in old_paths.items():
        if path not in new_paths:
            comparison.add("path_removed", True, path)
            continue
        new_item = new_paths[path]
        for method in HTTP_METHODS:
            existed = old_item.get(method) is not None
            exists = new_item.get(method) is not None
            if existed and exists:
                comparison.operation(path, method, old_item, new_item)
            elif existed:
                comparison.add("operation_removed", True, path, method)
            elif exists:
                comparison.add("operation_added", False, path, method)

    changes = tuple(sorted(comparison.changes, key=_sort_key))
    return OpenApiDiff(changes, any(change.breaking for change in changes))
