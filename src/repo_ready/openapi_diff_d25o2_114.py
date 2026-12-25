"""Classify the API changes between two OpenAPI 3.x documents.

Pure standard library.  :func:`compare_openapi` takes the ``base`` and
``candidate`` documents as dicts and returns an :class:`OpenApiDiff`: the
sorted change records and the ``has_breaking_changes`` gate verdict.

Breaking changes:

* a removed path, operation, response status code or media type;
* a parameter, request body or request field that is newly required;
* a narrowed ``enum`` (in a parameter, request or response), including an
  ``enum`` introduced where any value was allowed before;
* a removed response property.

Everything else that is reported is non-breaking: added paths, operations,
status codes, media types, request bodies, optional parameters, optional
request fields and response properties; widened enums; and removed
parameters, request bodies and request fields.

The supported schema subset is ``properties``, ``required``, ``enum``,
``items``, ``additionalProperties``, ``allOf``, ``readOnly``, ``writeOnly``
and local ``$ref``.  A ``readOnly`` property is ignored in requests (even when
listed in ``required``) and a ``writeOnly`` property in responses.  Other
keywords (such as ``type``, ``oneOf`` and ``anyOf``) are not compared.  The
contents of something wholly added or removed are not reported separately.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "OpenApiChange", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class OpenApiChange:
    """One change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for a whole path.
    ``location`` names what changed inside the operation, for example
    ``request.body[application/json].user.name``; it is empty for a whole
    path or operation.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes and the gate verdict."""

    changes: tuple[OpenApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(node: object, label: str) -> Mapping:
    """Return ``node`` as a mapping, treating an absent node as empty."""
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


def _array(node: object, label: str) -> list:
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{label} must be an array, got {type(node).__name__}")
    return node


def _target(document: Mapping, ref: object) -> object:
    """Return the object a local ``$ref`` pointer names."""
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"unresolved $ref {ref!r}")
        node = node[token]
    return node


def _resolve(document: Mapping, node: object, label: str) -> Mapping:
    """Follow ``$ref`` pointers from a non-schema object."""
    seen: set[str] = set()
    current = _mapping(node, label)
    while "$ref" in current:
        ref = current["$ref"]
        target = _target(document, ref)
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        current = _mapping(target, label)
    return current


def _flatten(document: Mapping, schemas: list) -> list[Mapping]:
    """Expand ``$ref`` and ``allOf`` into the schemas that all apply."""
    pending = list(schemas)
    parts: list[Mapping] = []
    seen: set[int] = set()
    while pending:
        schema = pending.pop(0)
        # OpenAPI 3.1 allows boolean schemas; they declare no fields.
        if schema is None or isinstance(schema, bool) or id(schema) in seen:
            continue
        part = _mapping(schema, "schema")
        seen.add(id(part))
        parts.append(part)
        if "$ref" in part:
            pending.append(_target(document, part["$ref"]))
        pending.extend(_array(part.get("allOf"), "'allOf'"))
    return parts


def _properties(parts: list[Mapping]) -> dict[str, list]:
    result: dict[str, list] = {}
    for part in parts:
        for name, schema in _mapping(part.get("properties"), "'properties'").items():
            result.setdefault(str(name), []).append(schema)
    return result


def _required(parts: list[Mapping]) -> set[str]:
    return {str(name) for part in parts for name in _array(part.get("required"), "'required'")}


def _hidden(document: Mapping, properties: dict[str, list], is_request: bool) -> set[str]:
    """Return the properties that are not sent in the given direction."""
    flag = "readOnly" if is_request else "writeOnly"
    return {
        name
        for name, schemas in properties.items()
        if any(part.get(flag) is True for part in _flatten(document, schemas))
    }


def _enum(parts: list[Mapping]) -> set[str] | None:
    """Return the allowed values as JSON text, ``None`` when unrestricted."""
    allowed: set[str] | None = None
    for part in parts:
        if "enum" not in part:
            continue
        values = {
            json.dumps(value, sort_keys=True, default=repr)
            for value in _array(part["enum"], "'enum'")
        }
        allowed = values if allowed is None else allowed & values
    return allowed


class _Comparer:
    """Collect the changes between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        self.path = ""
        self.method: str | None = None

    def add(self, kind: str, breaking: bool, location: str, detail: str = "") -> None:
        route = self.path if self.method is None else f"{self.method.upper()} {self.path}"
        subject = f"{route} {location}" if location else route
        message = f"{subject}: {kind.replace('_', ' ')}{detail}"
        self.changes.append(
            OpenApiChange(kind, breaking, self.path, self.method, location, message)
        )

    def schema(
        self,
        old: list,
        new: list,
        location: str,
        is_request: bool,
        ancestors: frozenset = frozenset(),
    ) -> None:
        old_parts = _flatten(self.base, old)
        new_parts = _flatten(self.candidate, new)
        # Bare ``$ref`` wrappers are left out so that recursion is seen at once.
        key = tuple(
            frozenset(id(part) for part in parts if set(part) != {"$ref"})
            for parts in (old_parts, new_parts)
        )
        if key in ancestors:  # recursive schema already being compared
            return
        ancestors = ancestors | {key}

        self.enum(_enum(old_parts), _enum(new_parts), location)

        old_properties = _properties(old_parts)
        new_properties = _properties(new_parts)
        # ``readOnly`` fields are not part of requests, nor ``writeOnly`` of responses.
        old_hidden = _hidden(self.base, old_properties, is_request)
        new_hidden = _hidden(self.candidate, new_properties, is_request)
        old_properties = {k: v for k, v in old_properties.items() if k not in old_hidden}
        new_properties = {k: v for k, v in new_properties.items() if k not in new_hidden}
        if is_request:
            required = _required(new_parts) - new_hidden
            for name in required - (_required(old_parts) - old_hidden):
                self.add("request_field_required", True, f"{location}.{name}")
            for name in new_properties.keys() - old_properties.keys():
                # Declaring a required field is not an optional addition.
                if name not in required:
                    self.add("optional_field_added", False, f"{location}.{name}")
            for name in old_properties.keys() - new_properties.keys():
                self.add("request_field_removed", False, f"{location}.{name}")
        else:
            for name in old_properties.keys() - new_properties.keys():
                self.add("response_property_removed", True, f"{location}.{name}")
            for name in new_properties.keys() - old_properties.keys():
                self.add("response_property_added", False, f"{location}.{name}")

        for name in old_properties.keys() & new_properties.keys():
            self.schema(
                old_properties[name],
                new_properties[name],
                f"{location}.{name}",
                is_request,
                ancestors,
            )

        for keyword, suffix in (("items", "[]"), ("additionalProperties", "{}")):
            old_children = [p[keyword] for p in old_parts if isinstance(p.get(keyword), Mapping)]
            new_children = [p[keyword] for p in new_parts if isinstance(p.get(keyword), Mapping)]
            if old_children or new_children:
                self.schema(
                    old_children, new_children, location + suffix, is_request, ancestors
                )

    def enum(self, old: set[str] | None, new: set[str] | None, location: str) -> None:
        if old == new:
            return
        if old is None:
            self.add("enum_narrowed", True, location, f" to [{', '.join(sorted(new))}]")
        elif new is None:
            self.add("enum_widened", False, location)
        elif old - new:
            self.add("enum_narrowed", True, location, f", removed [{', '.join(sorted(old - new))}]")
        else:
            self.add("enum_widened", False, location, f", added [{', '.join(sorted(new - old))}]")

    def content(self, old: Mapping, new: Mapping, location: str, is_request: bool) -> None:
        old_content = _mapping(old.get("content"), "'content'")
        new_content = _mapping(new.get("content"), "'content'")
        for media in old_content.keys() - new_content.keys():
            self.add("media_type_removed", True, f"{location}[{media}]")
        for media in new_content.keys() - old_content.keys():
            self.add("media_type_added", False, f"{location}[{media}]")
        for media in old_content.keys() & new_content.keys():
            label = f"{location}[{media}]"
            self.schema(
                [_mapping(old_content[media], label).get("schema")],
                [_mapping(new_content[media], label).get("schema")],
                label,
                is_request,
            )

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to each effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        # Operation parameters come last, so they override path-level ones.
        for owner in (item, operation):
            for entry in _array(owner.get("parameters"), "'parameters'"):
                parameter = _resolve(document, entry, "parameter")
                name, place = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(place, str):
                    raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
                result[(place, name)] = parameter
        return result

    def operation(
        self, old_item: Mapping, new_item: Mapping, old: Mapping, new: Mapping
    ) -> None:
        old_parameters = self.parameters(self.base, old_item, old)
        new_parameters = self.parameters(self.candidate, new_item, new)
        for key in old_parameters.keys() | new_parameters.keys():
            location = f"parameter[{key[0]}:{key[1]}]"
            before = old_parameters.get(key)
            after = new_parameters.get(key)
            was_required = before is not None and (
                key[0] == "path" or before.get("required") is True
            )
            if after is None:
                self.add("parameter_removed", False, location)
                continue
            if not was_required and (key[0] == "path" or after.get("required") is True):
                self.add("parameter_required", True, location)
            elif before is None:
                self.add("optional_parameter_added", False, location)
            if before is not None:
                self.schema([before.get("schema")], [after.get("schema")], location, True)

        self.request_body(old.get("requestBody"), new.get("requestBody"))
        self.responses(old.get("responses"), new.get("responses"))

    def request_body(self, old: object, new: object) -> None:
        location = "request.body"
        if old is None and new is None:
            return
        before = _resolve(self.base, old, location)
        after = _resolve(self.candidate, new, location)
        if new is None:
            self.add("request_body_removed", False, location)
            return
        newly_required = after.get("required") is True and before.get("required") is not True
        if newly_required:
            self.add("request_body_required", True, location)
        if old is None:
            if not newly_required:
                self.add("optional_request_body_added", False, location)
            return
        self.content(before, after, location, True)

    def responses(self, old: object, new: object) -> None:
        # Status codes may be integers when the document was loaded from YAML.
        before, after = (
            {
                str(code): response
                for code, response in _mapping(node, "'responses'").items()
                if not str(code).startswith("x-")
            }
            for node in (old, new)
        )
        for code in before.keys() - after.keys():
            self.add("response_status_removed", True, f"response[{code}]")
        for code in after.keys() - before.keys():
            self.add("response_status_added", False, f"response[{code}]")
        for code in before.keys() & after.keys():
            location = f"response[{code}]"
            self.content(
                _resolve(self.base, before[code], location),
                _resolve(self.candidate, after[code], location),
                location,
                False,
            )

    def run(self) -> None:
        old_paths, new_paths = (
            {
                path: item
                for path, item in _mapping(document.get("paths"), "'paths'").items()
                if not str(path).startswith("x-")
            }
            for document in (self.base, self.candidate)
        )
        for path in old_paths.keys() | new_paths.keys():
            self.path, self.method = path, None
            if path not in new_paths:
                self.add("path_removed", True, "")
                continue
            if path not in old_paths:
                self.add("path_added", False, "")
                continue
            old_item = _resolve(self.base, old_paths[path], f"path item {path}")
            new_item = _resolve(self.candidate, new_paths[path], f"path item {path}")
            for method in HTTP_METHODS:
                self.method = method
                old = old_item.get(method)
                new = new_item.get(method)
                if old is None and new is None:
                    continue
                if new is None:
                    self.add("operation_removed", True, "")
                elif old is None:
                    self.add("operation_added", False, "")
                else:
                    self.operation(
                        old_item,
                        new_item,
                        _mapping(old, f"operation {method} {path}"),
                        _mapping(new, f"operation {method} {path}"),
                    )


def _sort_key(change: OpenApiChange) -> tuple:
    method = -1 if change.method is None else HTTP_METHODS.index(change.method)
    return (change.path, method, change.location, change.kind, change.message)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare the ``base`` OpenAPI document with the ``candidate`` one.

    Args:
        base: The current document, as a dict.
        candidate: The proposed document, as a dict.

    Returns:
        The changes sorted by path, method (in :data:`HTTP_METHODS` order),
        location and kind, and whether any of them is breaking.

    Raises:
        TypeError: When a document is not a dict.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, cannot be resolved or (outside schemas)
            is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a dict, got {type(document).__name__}")
    comparer = _Comparer(base, candidate)
    comparer.run()
    changes = tuple(sorted(comparer.changes, key=_sort_key))
    return OpenApiDiff(changes, any(change.breaking for change in changes))
