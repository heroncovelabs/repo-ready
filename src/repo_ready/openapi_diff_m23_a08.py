"""Compare a subset of two OpenAPI 3.x documents and classify the API changes.

Pure standard library.  :func:`compare_openapi` takes the ``base`` and
``candidate`` documents as dicts and compares their paths, HTTP methods,
parameters, request bodies, response status codes and schemas.

Breaking changes:

* ``endpoint_removed``: a path and method that no longer exists.
* ``required_parameter_added``: a parameter that is newly required.
* ``request_body_required``: a request body that is newly required.
* ``required_field_added``: a request schema field that is newly required.
* ``enum_narrowed``: allowed values removed, or an ``enum`` newly imposed.
* ``type_changed``: a schema that declares a different ``type``.
* ``media_type_removed``: a request or response media type that is gone.
* ``response_removed``: a response status code that is gone.
* ``response_property_removed``: a response schema property that is gone.

Non-breaking changes: ``endpoint_added``, ``optional_parameter_added``,
``parameter_removed``, ``request_body_added``, ``request_body_removed``,
``media_type_added``, ``response_added``, ``optional_field_added``,
``request_field_removed``, ``response_property_added`` and ``enum_widened``.

Schemas are compared recursively through ``properties``, ``items`` and
``additionalProperties``, with ``allOf`` members combined and ``const`` read
as a one-value ``enum``.  ``oneOf``, ``anyOf`` and other keywords are not
compared.  ``readOnly`` properties are ignored in requests and ``writeOnly``
ones in responses.  Local ``$ref`` pointers are resolved and recursive schemas
are supported.  Paths are matched by their exact key.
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
    """One change to an operation.

    ``method`` is the lower-case HTTP method.  ``location`` names what changed
    inside the operation, such as ``parameters.query.limit`` or
    ``responses.200.application/json.items[].id``; it is empty when the change
    concerns the whole endpoint.  ``[]`` marks array items and ``{}`` marks
    ``additionalProperties``.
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
class OpenApiDiff:
    """The sorted changes and the gate verdict of one comparison."""

    changes: tuple[OpenApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object, label: str) -> Mapping:
    """Return ``node`` as a mapping, reading an absent value as empty."""
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


def _list(node: object, label: str) -> list:
    """Return ``node`` as a list, reading an absent value as empty."""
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
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node, label)


def _value_key(value: object) -> str:
    """Canonical JSON text of an enum value, so ``1`` and ``true`` differ."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return json.dumps(value, sort_keys=True)


@dataclass
class _Schema:
    """The compared keywords of a schema and all of its ``allOf`` members."""

    identity: frozenset[int]
    types: frozenset[str] | None
    enum: frozenset[str] | None
    required: set[str]
    properties: dict[str, list[object]]
    items: list[object]
    additional: list[object]


def _schema(document: Mapping, nodes: list[object], label: str) -> _Schema:
    """Combine the schema ``nodes`` that apply to one value."""
    result = _Schema(frozenset(), None, None, set(), {}, [], [])
    seen: set[int] = set()
    pending = list(nodes)
    while pending:
        node = pending.pop(0)
        if isinstance(node, bool):
            continue
        schema = _resolve(document, node, label)
        if id(schema) in seen:
            continue
        seen.add(id(schema))
        pending.extend(_list(schema.get("allOf"), f"{label}: 'allOf'"))

        declared = schema.get("type")
        if declared is not None:
            names = [declared] if isinstance(declared, str) else declared
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                raise ValueError(f"{label}: 'type' must be a string or an array of strings")
            found = frozenset(names)
            result.types = found if result.types is None else result.types & found

        for keyword in ("enum", "const"):
            if keyword not in schema:
                continue
            values = (
                _list(schema[keyword], f"{label}: 'enum'")
                if keyword == "enum"
                else [schema[keyword]]
            )
            keys = frozenset(_value_key(value) for value in values)
            result.enum = keys if result.enum is None else result.enum & keys

        for name in _list(schema.get("required"), f"{label}: 'required'"):
            if not isinstance(name, str):
                raise ValueError(f"{label}: 'required' entries must be strings")
            result.required.add(name)
        for name, child in _mapping(schema.get("properties"), f"{label}: 'properties'").items():
            result.properties.setdefault(name, []).append(child)
        if "items" in schema:
            result.items.append(schema["items"])
        if isinstance(schema.get("additionalProperties"), Mapping):
            result.additional.append(schema["additionalProperties"])
    result.identity = frozenset(seen)
    return result


def _flagged(document: Mapping, nodes: list[object], flag: str, label: str) -> bool:
    return any(
        not isinstance(node, bool) and _resolve(document, node, label).get(flag) is True
        for node in nodes
    )


class _Comparison:
    """Collects the changes between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: set[OpenApiChange] = set()
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, detail: str) -> None:
        subject = f"{self.method.upper()} {self.path}"
        if location:
            subject = f"{subject} {location}"
        self.changes.add(
            OpenApiChange(
                self.path, self.method, location, kind, breaking, f"{subject}: {detail}"
            )
        )

    def schemas(
        self,
        old_nodes: list[object],
        new_nodes: list[object],
        location: str,
        in_request: bool,
        ancestors: frozenset = frozenset(),
    ) -> None:
        """Compare the schemas of one value, then those of its children."""
        label = f"{self.method.upper()} {self.path} {location}"
        old = _schema(self.base, old_nodes, f"base {label}")
        new = _schema(self.candidate, new_nodes, f"candidate {label}")
        pair = (old.identity, new.identity)
        if pair in ancestors:
            return
        ancestors = ancestors | {pair}

        if old.types is not None and new.types is not None and old.types != new.types:
            self.add(
                location, "type_changed", True,
                f"type changed from {sorted(old.types)} to {sorted(new.types)}",
            )
        self.enums(old.enum, new.enum, location)

        ignored = "readOnly" if in_request else "writeOnly"
        old_names = {
            name
            for name, nodes in old.properties.items()
            if not _flagged(self.base, nodes, ignored, f"base {label}")
        }
        new_names = {
            name
            for name, nodes in new.properties.items()
            if not _flagged(self.candidate, nodes, ignored, f"candidate {label}")
        }
        newly_required: set[str] = set()
        if in_request:
            skipped = set(new.properties) - new_names
            # A field base ignored in requests did not have to be sent before.
            old_required = old.required - (set(old.properties) - old_names)
            newly_required = new.required - old_required - skipped
        for name in newly_required:
            self.add(
                f"{location}.{name}", "required_field_added", True,
                "request field is newly required",
            )
        for name in new_names - old_names - newly_required:
            kind = "optional_field_added" if in_request else "response_property_added"
            # A field that was already required is not an optional addition.
            if not (in_request and name in new.required):
                self.add(f"{location}.{name}", kind, False, "property was added")
        for name in old_names - new_names:
            kind = "request_field_removed" if in_request else "response_property_removed"
            self.add(f"{location}.{name}", kind, not in_request, "property was removed")
        for name in old_names & new_names:
            self.schemas(
                old.properties[name], new.properties[name],
                f"{location}.{name}", in_request, ancestors,
            )
        for suffix, old_children, new_children in (
            ("[]", old.items, new.items),
            ("{}", old.additional, new.additional),
        ):
            if old_children or new_children:
                self.schemas(
                    old_children, new_children, location + suffix, in_request, ancestors
                )

    def enums(
        self, old: frozenset[str] | None, new: frozenset[str] | None, location: str
    ) -> None:
        if old == new:
            return
        if new is None:
            self.add(location, "enum_widened", False, "enum restriction was removed")
        elif old is None:
            self.add(
                location, "enum_narrowed", True,
                f"values are now restricted to [{', '.join(sorted(new))}]",
            )
        else:
            if old - new:
                self.add(
                    location, "enum_narrowed", True,
                    f"enum values removed: {', '.join(sorted(old - new))}",
                )
            if new - old:
                self.add(
                    location, "enum_widened", False,
                    f"enum values added: {', '.join(sorted(new - old))}",
                )

    def content(
        self, old: Mapping, new: Mapping, location: str, in_request: bool
    ) -> None:
        """Compare the ``content`` of two request bodies or responses."""
        old_content = _mapping(old.get("content"), f"base {location} content")
        new_content = _mapping(new.get("content"), f"candidate {location} content")
        for media in old_content.keys() - new_content.keys():
            self.add(f"{location}.{media}", "media_type_removed", True, "media type was removed")
        for media in new_content.keys() - old_content.keys():
            self.add(f"{location}.{media}", "media_type_added", False, "media type was added")
        for media in old_content.keys() & new_content.keys():
            old_media = _mapping(old_content[media], f"base {location}.{media}")
            new_media = _mapping(new_content[media], f"candidate {location}.{media}")
            self.schemas(
                [old_media["schema"]] if "schema" in old_media else [],
                [new_media["schema"]] if "schema" in new_media else [],
                f"{location}.{media}",
                in_request,
            )

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping, label: str
    ) -> dict[tuple[str, str], Mapping]:
        """Effective parameters: path-level ones overridden by the operation's."""
        result: dict[tuple[str, str], Mapping] = {}
        for owner in (item, operation):
            for entry in _list(owner.get("parameters"), f"{label}: 'parameters'"):
                parameter = _resolve(document, entry, f"{label}: parameter")
                name, place = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(place, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                result[(place, name)] = parameter
        return result

    def operation(self, old_item: Mapping, new_item: Mapping) -> None:
        """Compare the current method of a path present in both documents."""
        label = f"{self.method.upper()} {self.path}"
        old = _mapping(old_item[self.method], f"base {label}")
        new = _mapping(new_item[self.method], f"candidate {label}")
        self.compare_parameters(
            self.parameters(self.base, old_item, old, f"base {label}"),
            self.parameters(self.candidate, new_item, new, f"candidate {label}"),
        )
        self.compare_request(old, new)
        self.compare_responses(old, new)

    def compare_parameters(self, old: dict, new: dict) -> None:
        for key in old.keys() | new.keys():
            place, name = key
            location = f"parameters.{place}.{name}"
            if key not in new:
                self.add(location, "parameter_removed", False, "parameter was removed")
                continue
            required = place == "path" or new[key].get("required") is True
            was_required = key in old and (
                place == "path" or old[key].get("required") is True
            )
            if required and not was_required:
                self.add(
                    location, "required_parameter_added", True, "parameter is newly required"
                )
            elif key not in old:
                self.add(
                    location, "optional_parameter_added", False, "optional parameter was added"
                )
            if key not in old:
                continue
            if "content" in old[key] or "content" in new[key]:
                self.content(old[key], new[key], location, True)
            else:
                self.schemas(
                    [old[key]["schema"]] if "schema" in old[key] else [],
                    [new[key]["schema"]] if "schema" in new[key] else [],
                    location,
                    True,
                )

    def compare_request(self, old_operation: Mapping, new_operation: Mapping) -> None:
        had = old_operation.get("requestBody") is not None
        has = new_operation.get("requestBody") is not None
        old = _resolve(self.base, old_operation.get("requestBody"), "base requestBody")
        new = _resolve(
            self.candidate, new_operation.get("requestBody"), "candidate requestBody"
        )
        if new.get("required") is True and old.get("required") is not True:
            self.add(
                "requestBody", "request_body_required", True, "request body is newly required"
            )
        elif has and not had:
            self.add("requestBody", "request_body_added", False, "optional request body added")
        if had and not has:
            self.add("requestBody", "request_body_removed", False, "request body was removed")
        if had and has:
            self.content(old, new, "requestBody", True)

    def compare_responses(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old, new = (
            {
                str(code): response
                for code, response in _mapping(
                    operation.get("responses"), f"{label} responses"
                ).items()
                if not str(code).startswith("x-")
            }
            for operation, label in ((old_operation, "base"), (new_operation, "candidate"))
        )
        for code in old.keys() - new.keys():
            self.add(f"responses.{code}", "response_removed", True, "status code was removed")
        for code in new.keys() - old.keys():
            self.add(f"responses.{code}", "response_added", False, "status code was added")
        for code in old.keys() & new.keys():
            self.content(
                _resolve(self.base, old[code], f"base response {code}"),
                _resolve(self.candidate, new[code], f"candidate response {code}"),
                f"responses.{code}",
                False,
            )


def _paths(document: object, label: str) -> dict[str, Mapping]:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a dict, got {type(document).__name__}")
    paths = _mapping(document.get("paths"), f"{label}: 'paths'")
    return {
        path: _resolve(document, item, f"{label}: path item {path!r}")
        for path, item in paths.items()
        if not path.startswith("x-")
    }


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The changes sorted by path, method (in :data:`HTTP_METHODS` order),
        location, kind and message, with ``has_breaking_changes`` true when
        any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    old_paths = _paths(base, "base")
    new_paths = _paths(candidate, "candidate")
    comparison = _Comparison(base, candidate)
    for path in old_paths.keys() | new_paths.keys():
        old_item = old_paths.get(path, {})
        new_item = new_paths.get(path, {})
        for method in HTTP_METHODS:
            comparison.path, comparison.method = path, method
            had = old_item.get(method) is not None
            has = new_item.get(method) is not None
            if had and has:
                comparison.operation(old_item, new_item)
            elif had:
                comparison.add("", "endpoint_removed", True, "endpoint was removed")
            elif has:
                comparison.add("", "endpoint_added", False, "endpoint was added")
    changes = tuple(
        sorted(
            comparison.changes,
            key=lambda c: (
                c.path, HTTP_METHODS.index(c.method), c.location, c.kind, c.message
            ),
        )
    )
    return OpenApiDiff(changes, any(change.breaking for change in changes))
