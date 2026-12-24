"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi_specs` compares a base and a
candidate document and returns an :class:`OpenApiDiffReport` holding sorted
:class:`ApiChange` records and the ``has_breaking_changes`` gate verdict.

Compared, for every HTTP method of every path:

* the endpoint itself: removed is breaking, added is not;
* parameters: newly required or removed is breaking, a new optional one is not;
* the request body: newly required or removed is breaking;
* media types and response status codes: removed is breaking, added is not;
* the schemas of parameters, request bodies and responses, recursively through
  ``properties``, ``items`` and schema-valued ``additionalProperties``.

Schema changes depend on who produces the data:

========================  =============  =============
change                    in a request   in a response
========================  =============  =============
field removed             breaking       breaking
optional field added      non-breaking   non-breaking
required field added      breaking       non-breaking
field became required     breaking       non-breaking
field became optional     non-breaking   breaking
enum narrowed             breaking       breaking
enum widened              non-breaking   breaking
type no longer allowed    breaking       non-breaking
type newly allowed        non-breaking   breaking
========================  =============  =============

Local ``$ref`` pointers are resolved (keywords next to a ``$ref`` are ignored),
``allOf`` branches are merged, and recursive schemas are supported.
``readOnly`` fields are ignored in requests and ``writeOnly`` ones in responses.
Paths are matched by their exact key.  Outside the supported subset, and
therefore not reported, are ``oneOf``/``anyOf``/``not``, value constraints such
as ``maxLength``, response headers, callbacks, webhooks and security.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiffReport", "diff_openapi_specs"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"

#: A schema as the resolved mappings that all apply to it; empty accepts anything.
_Parts = tuple[Mapping, ...]


@dataclass(frozen=True)
class ApiChange:
    """One change between two OpenAPI documents.

    ``location`` names the part of the operation, such as
    ``parameters.query.limit``, ``requestBody.application/json`` or
    ``responses.200``; it is empty for a change to the endpoint itself.
    ``field`` is the dotted path of a schema field, with ``[]`` for array items
    and ``*`` for additional properties; it is empty for the schema's root.
    """

    path: str
    method: str
    location: str
    field: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Changes sorted by path, method, location, field and kind."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass(frozen=True)
class _SchemaView:
    """The supported keywords of a schema; ``None`` means unrestricted."""

    types: set[str] | None
    enum: set[str] | None
    properties: dict[str, _Parts]
    required: set[str]
    items: _Parts
    additional: _Parts


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _covers(types: set[str], name: str) -> bool:
    return name in types or (name == "integer" and "number" in types)


def _uncovered(types: set[str], others: set[str]) -> set[str]:
    """Return the members of ``types`` that ``others`` does not accept."""
    return {name for name in types if not _covers(others, name)}


def _describe(values: set[str] | None) -> str:
    return "any" if values is None else "[" + ", ".join(sorted(values)) + "]"


class _Document:
    """Typed access to one OpenAPI document."""

    def __init__(self, root: object, label: str) -> None:
        if not isinstance(root, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(root).__name__}")
        self.root = root
        self.label = label

    def resolve(self, node: object) -> object:
        """Follow local ``$ref`` pointers from ``node`` to the object they name."""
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
        return node

    def mapping(self, node: object, what: str) -> Mapping:
        """Resolve ``node`` to a mapping, treating an absent one as empty."""
        node = self.resolve(node)
        if node is None:
            return {}
        if not isinstance(node, Mapping):
            raise ValueError(f"{self.label}: {what} must be an object")
        return node

    def array(self, node: object, what: str) -> list:
        if node is None:
            return []
        if not isinstance(node, list):
            raise ValueError(f"{self.label}: {what} must be an array")
        return node

    def operations(self) -> dict[tuple[str, str], tuple[Mapping, Mapping]]:
        """Map each ``(path, method)`` to its path item and operation."""
        result: dict[tuple[str, str], tuple[Mapping, Mapping]] = {}
        for path, raw_item in self.mapping(self.root.get("paths"), "paths").items():
            if not str(path).startswith("/"):
                continue  # Specification extension such as ``x-internal``.
            item = self.mapping(raw_item, f"path item {path}")
            for method in HTTP_METHODS:
                if item.get(method) is not None:
                    operation = self.mapping(item[method], f"operation {method.upper()} {path}")
                    result[(path, method)] = (item, operation)
        return result

    def parameters(self, item: Mapping, operation: Mapping) -> dict[str, Mapping]:
        """Map ``in.name`` to each effective parameter of an operation."""
        result: dict[str, Mapping] = {}
        for owner in (item, operation):  # Operation parameters override the path's.
            for entry in self.array(owner.get("parameters"), "parameters"):
                parameter = self.mapping(entry, "parameter")
                name, place = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(place, str):
                    raise ValueError(f"{self.label}: parameter needs string 'name' and 'in'")
                # Header names are case-insensitive.
                result[f"{place}.{name.lower() if place == 'header' else name}"] = parameter
        return result

    def parameter_schema(self, parameter: Mapping) -> _Parts:
        if "schema" in parameter:
            return self.schema(parameter["schema"])
        # A parameter without ``schema`` declares ``content`` with one media type.
        for media in self.mapping(parameter.get("content"), "content").values():
            return self.media_schema(media)
        return ()

    def media_schema(self, media: object) -> _Parts:
        return self.schema(self.mapping(media, "media type").get("schema"))

    def responses(self, operation: Mapping) -> dict[str, Mapping]:
        """Map status codes, which YAML may load as integers, to responses."""
        return {
            str(code): self.mapping(response, f"response {code}")
            for code, response in self.mapping(operation.get("responses"), "responses").items()
            if not str(code).startswith("x-")
        }

    def schema(self, node: object) -> _Parts:
        node = self.resolve(node)
        if node is None or isinstance(node, bool):
            return ()
        return (self.mapping(node, "schema"),)

    def view(self, parts: _Parts, direction: str) -> _SchemaView:
        """Merge ``parts`` and their ``allOf`` branches into one view."""
        types: set[str] | None = None
        enum: set[str] | None = None
        properties: dict[str, _Parts] = {}
        required: set[str] = set()
        items: _Parts = ()
        additional: _Parts = ()
        implied: set[str] = set()
        pending = list(parts)
        seen: set[int] = set()
        while pending:
            schema = pending.pop(0)
            if id(schema) in seen:
                continue
            seen.add(id(schema))
            declared = self._types(schema)
            if declared is not None:
                if types is None:
                    types = declared
                else:
                    types = {name for name in types if _covers(declared, name)} | {
                        name for name in declared if _covers(types, name)
                    }
            if schema.get("enum") is not None:
                values = {_canonical(value) for value in self.array(schema["enum"], "enum")}
                enum = values if enum is None else enum & values
            if "properties" in schema:
                implied.add("object")
            for name, child in self.mapping(schema.get("properties"), "properties").items():
                properties[str(name)] = properties.get(str(name), ()) + self.schema(child)
            required.update(str(name) for name in self.array(schema.get("required"), "required"))
            if "items" in schema:
                implied.add("array")
                items += self.schema(schema["items"])
            additional += self.schema(schema.get("additionalProperties"))
            for branch in self.array(schema.get("allOf"), "allOf"):
                pending.extend(self.schema(branch))

        flag = "readOnly" if direction == _REQUEST else "writeOnly"
        for name in list(properties):
            if any(part.get(flag) is True for part in properties[name]):
                del properties[name]
                required.discard(name)
        # ``type`` is often left out next to ``properties`` or ``items``.
        return _SchemaView(types or implied or None, enum, properties, required, items, additional)

    def _types(self, schema: Mapping) -> set[str] | None:
        declared = schema.get("type")
        if declared is None:
            return None
        types = {declared} if isinstance(declared, str) else set(self.array(declared, "type"))
        if schema.get("nullable") is True:
            types.add("null")
        return types


class _OperationDiff:
    """Collects the changes of one operation present in both documents."""

    def __init__(self, base: _Document, candidate: _Document, path: str, method: str) -> None:
        self.base = base
        self.candidate = candidate
        self.path = path
        self.method = method
        self.changes: list[ApiChange] = []
        self._active: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
        # Pairs without changes under the current root schema.  Skipping them keeps
        # densely cross-referenced schemas from being walked once per possible route.
        self._unchanged: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()

    def add(self, location: str, field: str, kind: str, breaking: bool, detail: str) -> None:
        message = f"{self.method.upper()} {self.path}: {detail}"
        self.changes.append(
            ApiChange(self.path, self.method, location, field, kind, breaking, message)
        )

    def compare_parameters(self, old: dict[str, Mapping], new: dict[str, Mapping]) -> None:
        for key in sorted(old.keys() | new.keys()):
            location = f"parameters.{key}"
            if key not in new:
                self.add(location, "", "parameter_removed", True, f"parameter {key} was removed")
                continue
            now = self._is_required(new[key])
            if key not in old:
                kind = "required_parameter_added" if now else "optional_parameter_added"
                state = "required" if now else "optional"
                self.add(location, "", kind, now, f"{state} parameter {key} was added")
                continue
            if now != self._is_required(old[key]):
                state = "required" if now else "optional"
                self.add(
                    location, "", f"parameter_became_{state}", now, f"parameter {key} became {state}"
                )
            self.compare_schemas(
                self.base.parameter_schema(old[key]),
                self.candidate.parameter_schema(new[key]),
                _REQUEST, location, "",
            )

    @staticmethod
    def _is_required(parameter: Mapping) -> bool:
        return parameter["in"] == "path" or parameter.get("required") is True

    def compare_request_bodies(self, old: object, new: object) -> None:
        location = "requestBody"
        if old is None and new is None:
            return
        if new is None:
            self.add(location, "", "request_body_removed", True, "request body was removed")
            return
        new_body = self.candidate.mapping(new, "requestBody")
        now = new_body.get("required") is True
        state = "required" if now else "optional"
        if old is None:
            self.add(
                location, "", f"{state}_request_body_added", now, f"{state} request body was added"
            )
            return
        old_body = self.base.mapping(old, "requestBody")
        if now != (old_body.get("required") is True):
            self.add(location, "", f"request_body_became_{state}", now, f"request body became {state}")
        self.compare_content(old_body, new_body, _REQUEST, location)

    def compare_responses(self, old: dict[str, Mapping], new: dict[str, Mapping]) -> None:
        for code in sorted(old.keys() | new.keys()):
            location = f"responses.{code}"
            if code not in new:
                self.add(location, "", "response_removed", True, f"response {code} was removed")
            elif code not in old:
                self.add(location, "", "response_added", False, f"response {code} was added")
            else:
                self.compare_content(old[code], new[code], _RESPONSE, location)

    def compare_content(self, old: Mapping, new: Mapping, direction: str, location: str) -> None:
        old_content = self.base.mapping(old.get("content"), "content")
        new_content = self.candidate.mapping(new.get("content"), "content")
        for media in sorted(old_content.keys() | new_content.keys()):
            place = f"{location}.{media}"
            if media not in new_content:
                self.add(
                    place, "", "media_type_removed", True, f"{direction} media type {media} was removed"
                )
            elif media not in old_content:
                self.add(
                    place, "", "media_type_added", False, f"{direction} media type {media} was added"
                )
            else:
                self.compare_schemas(
                    self.base.media_schema(old_content[media]),
                    self.candidate.media_schema(new_content[media]),
                    direction, place, "",
                )

    def compare_schemas(
        self, old_parts: _Parts, new_parts: _Parts, direction: str, location: str, field: str
    ) -> None:
        key = (tuple(map(id, old_parts)), tuple(map(id, new_parts)))
        if not self._active:
            self._unchanged.clear()
        if key in self._active or key in self._unchanged:
            return  # Already being compared (recursive schema) or known to match.
        self._active.add(key)
        known_changes = len(self.changes)
        old = self.base.view(old_parts, direction)
        new = self.candidate.view(new_parts, direction)
        if self._compare_types(old.types, new.types, direction, location, field):
            self._compare_enums(old.enum, new.enum, direction, location, field)
            self._compare_fields(old, new, direction, location, field)
            self.compare_schemas(old.items, new.items, direction, location, f"{field}[]")
            if old.additional and new.additional:
                self.compare_schemas(
                    old.additional, new.additional, direction, location, self._child(field, "*")
                )
        self._active.discard(key)
        if len(self.changes) == known_changes:
            self._unchanged.add(key)

    @staticmethod
    def _child(field: str, name: str) -> str:
        return f"{field}.{name}" if field else name

    def _compare_types(
        self, old: set[str] | None, new: set[str] | None, direction: str, location: str, field: str
    ) -> bool:
        """Report a type change; return whether the schemas are still comparable."""
        if old == new:
            return True
        lost = old is None or (new is not None and bool(_uncovered(old, new)))
        gained = new is None or (old is not None and bool(_uncovered(new, old)))
        if lost or gained:
            self.add(
                location, field, "type_changed", lost if direction == _REQUEST else gained,
                f"{direction} type of {field or 'schema'} changed"
                f" from {_describe(old)} to {_describe(new)}",
            )
        if old is None or new is None:
            return True
        return _uncovered(old, new) != old or _uncovered(new, old) != new

    def _compare_enums(
        self, old: set[str] | None, new: set[str] | None, direction: str, location: str, field: str
    ) -> None:
        if old == new:
            return
        subject = f"{direction} enum of {field or 'schema'}"
        if new is not None and (old is None or old - new):
            detail = "was introduced" if old is None else f"no longer allows {_describe(old - new)}"
            self.add(location, field, "enum_narrowed", True, f"{subject} {detail}")
        if old is not None and (new is None or new - old):
            detail = "was dropped" if new is None else f"now allows {_describe(new - old)}"
            self.add(
                location, field, "enum_widened", direction == _RESPONSE, f"{subject} {detail}"
            )

    def _compare_fields(
        self, old: _SchemaView, new: _SchemaView, direction: str, location: str, field: str
    ) -> None:
        old_names = old.properties.keys() | old.required
        new_names = new.properties.keys() | new.required
        is_request = direction == _REQUEST
        for name in sorted(old_names | new_names):
            child = self._child(field, name)
            if name not in new_names:
                self.add(
                    location, child, "field_removed", True, f"{direction} field {child} was removed"
                )
                continue
            now = name in new.required
            state = "required" if now else "optional"
            if name not in old_names:
                self.add(
                    location, child, f"{state}_field_added", now and is_request,
                    f"{state} {direction} field {child} was added",
                )
                continue
            if now != (name in old.required):
                self.add(
                    location, child, f"field_became_{state}", now == is_request,
                    f"{direction} field {child} became {state}",
                )
            self.compare_schemas(
                old.properties.get(name, ()), new.properties.get(name, ()), direction, location, child
            )


def _sort_key(change: ApiChange) -> tuple[str, ...]:
    return (
        change.path, change.method, change.location, change.field, change.kind, change.message
    )


def diff_openapi_specs(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The published document, as a parsed mapping.
        candidate: The proposed document, as a parsed mapping.

    Returns:
        A report whose ``changes`` are sorted by path, method, location, field
        and kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    old_document = _Document(base, "base")
    new_document = _Document(candidate, "candidate")
    old_operations = old_document.operations()
    new_operations = new_document.operations()
    changes: list[ApiChange] = []
    for path, method in old_operations.keys() | new_operations.keys():
        diff = _OperationDiff(old_document, new_document, path, method)
        if (path, method) not in new_operations:
            diff.add("", "", "endpoint_removed", True, "endpoint was removed")
        elif (path, method) not in old_operations:
            diff.add("", "", "endpoint_added", False, "endpoint was added")
        else:
            old_item, old_operation = old_operations[(path, method)]
            new_item, new_operation = new_operations[(path, method)]
            diff.compare_parameters(
                old_document.parameters(old_item, old_operation),
                new_document.parameters(new_item, new_operation),
            )
            diff.compare_request_bodies(
                old_operation.get("requestBody"), new_operation.get("requestBody")
            )
            diff.compare_responses(
                old_document.responses(old_operation), new_document.responses(new_operation)
            )
        changes.extend(diff.changes)
    return OpenApiDiffReport(tuple(sorted(changes, key=_sort_key)))
