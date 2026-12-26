"""Compare two OpenAPI 3.x documents and gate on breaking API changes.

Pure standard library.  :func:`compare_openapi` compares a *base* and a
*candidate* document, given as parsed mappings, and returns an
:class:`OpenApiDiff`: a sorted tuple of :class:`ApiChange` records plus the
``has_breaking_changes`` verdict.

=============================  ==============  ==============
Kind                           In a request    In a response
=============================  ==============  ==============
``endpoint_removed``           breaking        (whole operation)
``endpoint_added``             non-breaking    (whole operation)
``required_parameter_added``   breaking        --
``optional_parameter_added``   non-breaking    --
``parameter_removed``          non-breaking    --
``parameter_became_required``  breaking        --
``parameter_became_optional``  non-breaking    --
``required_body_added``        breaking        --
``optional_body_added``        non-breaking    --
``body_removed``               breaking        --
``body_became_required``       breaking        --
``body_became_optional``       non-breaking    --
``status_removed``             --              breaking
``status_added``               --              non-breaking
``media_type_removed``         breaking        breaking
``media_type_added``           non-breaking    non-breaking
``required_property_added``    breaking        --
``property_added``             non-breaking    non-breaking
``property_removed``           see below       breaking
``property_became_required``   breaking        non-breaking
``property_became_optional``   non-breaking    breaking
``type_changed``               if narrowed     if widened
``enum_narrowed``              breaking        breaking
``enum_widened``               non-breaking    breaking
``extra_properties_denied``    breaking        non-breaking
``extra_properties_allowed``   non-breaking    non-breaking
=============================  ==============  ==============

Removing a request property is breaking only when the candidate schema sets
``additionalProperties: false`` and so rejects clients that still send it.
Introducing an ``enum`` narrows it and dropping one widens it.

Schemas are compared recursively through ``properties``, ``items``,
``additionalProperties`` and ``allOf`` (whose branches are merged).  Local
``$ref`` pointers are resolved and recursive schemas are supported.
``readOnly`` properties are ignored in requests and ``writeOnly`` ones in
responses.  A schema without ``type`` accepts every type, unless its
``properties`` or ``items`` imply an object or an array.

Not compared: ``oneOf``, ``anyOf``, ``not``, ``const``, numeric and length
bounds, ``pattern``, ``format``, response headers, security, callbacks and
webhooks.  Paths and status codes are matched by their exact key, so renaming
a template parameter is a removed plus an added endpoint.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from urllib.parse import unquote

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_PARAMETER_LOCATIONS = ("path", "query", "header", "cookie")
_STATUS = re.compile(r"[1-5](?:[0-9]{2}|XX)|default")
# "integer" is left out because "number" covers it.
_ANY_TYPE = frozenset({"array", "boolean", "null", "number", "object", "string"})
_TYPE_NAMES = _ANY_TYPE | {"integer"}
# Equivalent of the boolean schema ``false``, which accepts no value.
_NEVER: Mapping = {"enum": []}


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method.  ``location`` is a JSON Pointer
    style position inside the operation, such as
    ``/responses/200/content/application~1json/schema/properties/id``; it is
    empty when the change concerns the whole operation.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return the change as a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes, sorted by path, method, location and kind."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Whether at least one change is breaking."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        """Return the verdict and changes as a JSON-serializable dictionary."""
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass(frozen=True)
class _Parameter:
    """An effective operation parameter."""

    required: bool
    definition: Mapping


@dataclass
class _Schema:
    """The merged constraints of a schema and its ``$ref``/``allOf`` parts.

    Sub-schemas are lists of raw schemas that must all hold.
    """

    types: frozenset[str] = _ANY_TYPE
    enum: dict[str, object] | None = None
    properties: dict[str, list[object]] = field(default_factory=dict)
    required: set[str] = field(default_factory=set)
    items: list[object] = field(default_factory=list)
    additional: list[object] = field(default_factory=list)
    closed: bool = False


def _mapping(value: object, where: str) -> Mapping:
    """Return ``value`` if it is an object, else raise ``ValueError``."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be an object, got {type(value).__name__}")
    return value


def _array(value: object, where: str) -> list:
    """Return ``value`` if it is an array, else raise ``ValueError``."""
    if not isinstance(value, list):
        raise ValueError(f"{where} must be an array, got {type(value).__name__}")
    return value


def _is_required(node: Mapping, where: str) -> bool:
    """Read the boolean ``required`` field of a parameter or request body."""
    required = node.get("required", False)
    if not isinstance(required, bool):
        raise ValueError(f"{where}: 'required' must be a boolean, got {required!r}")
    return required


def _escape(token: str) -> str:
    """Escape one JSON Pointer token."""
    return token.replace("~", "~0").replace("/", "~1")


def _enum_key(value: object, where: str) -> str:
    """Return a text key under which equal JSON values, and only those, match."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{where}: enum value {value!r} is not valid JSON: {error}") from None


def _covers(wider: frozenset[str], narrower: frozenset[str]) -> bool:
    """Whether every value of the ``narrower`` types is one of ``wider``."""
    return all(name in wider or (name == "integer" and "number" in wider) for name in narrower)


def _common_types(left: frozenset[str], right: frozenset[str]) -> frozenset[str]:
    """Return the types accepted by both sets."""
    return frozenset(
        {name for name in left if _covers(right, frozenset({name}))}
        | {name for name in right if _covers(left, frozenset({name}))}
    )


def _describe_types(types: frozenset[str]) -> str:
    """Render a type set for a message."""
    return "any" if types == _ANY_TYPE else "|".join(sorted(types)) or "none"


class _Document:
    """Validated read access to one OpenAPI document."""

    def __init__(self, root: object, label: str) -> None:
        if not isinstance(root, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(root).__name__}")
        version = root.get("openapi")
        if not isinstance(version, str) or not version.startswith("3."):
            raise ValueError(f"{label}: 'openapi' must be a 3.x version string, got {version!r}")
        self.root = root
        self.label = label
        self.is_30 = version.startswith("3.0")

    def lookup(self, ref: object) -> object:
        """Return the node that the local pointer ``ref`` names."""
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{self.label}: only local $ref pointers are supported, got {ref!r}")
        node: object = self.root
        for raw in unquote(ref[2:]).split("/"):
            token = raw.replace("~1", "/").replace("~0", "~")
            if isinstance(node, Mapping) and token in node:
                node = node[token]
            elif isinstance(node, list) and token.isdecimal() and int(token) < len(node):
                node = node[int(token)]
            else:
                raise ValueError(f"{self.label}: unresolved $ref {ref!r}")
        return node

    def resolve(self, node: object) -> object:
        """Follow ``$ref`` pointers from ``node`` to a node without one."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            node = self.lookup(ref)
            if ref in seen:
                raise ValueError(f"{self.label}: circular $ref {ref!r}")
            seen.add(ref)
        return node

    def operations(self) -> dict[tuple[str, str], tuple[Mapping, Mapping]]:
        """Map each ``(path, method)`` to its path item and operation."""
        paths = _mapping(self.root.get("paths", {}), f"{self.label}: 'paths'")
        result: dict[tuple[str, str], tuple[Mapping, Mapping]] = {}
        for path, raw_item in paths.items():
            if isinstance(path, str) and path.startswith("x-"):
                continue
            if not isinstance(path, str) or not path.startswith("/"):
                raise ValueError(f"{self.label}: path {path!r} must be a string starting with '/'")
            item = _mapping(self.resolve(raw_item), f"{self.label}: path item {path!r}")
            for method in HTTP_METHODS:
                if method in item:
                    where = f"{self.label}: operation {method.upper()} {path}"
                    result[path, method] = (item, _mapping(item[method], where))
        return result

    def parameters(self, item: Mapping, operation: Mapping) -> dict[tuple[str, str], _Parameter]:
        """Return the operation's parameters, which override those of its path."""
        return {**self._declared_parameters(item), **self._declared_parameters(operation)}

    def _declared_parameters(self, owner: Mapping) -> dict[tuple[str, str], _Parameter]:
        """Map ``(location, name)`` to each parameter that ``owner`` lists."""
        result: dict[tuple[str, str], _Parameter] = {}
        for raw in _array(owner.get("parameters", []), f"{self.label}: 'parameters'"):
            node = _mapping(self.resolve(raw), f"{self.label}: parameter")
            name, location = node.get("name"), node.get("in")
            if not isinstance(name, str) or not name:
                raise ValueError(f"{self.label}: parameter 'name' must be a non-empty string")
            where = f"{self.label}: parameter {name!r}"
            if location not in _PARAMETER_LOCATIONS:
                raise ValueError(
                    f"{where}: 'in' must be one of {', '.join(_PARAMETER_LOCATIONS)},"
                    f" got {location!r}"
                )
            # HTTP header names are case-insensitive.
            key = (location, name.lower() if location == "header" else name)
            if key in result:
                raise ValueError(f"{where} is declared twice in {location}")
            required = _is_required(node, where) or location == "path"
            result[key] = _Parameter(required, node)
        return result

    def request_body(self, operation: Mapping) -> Mapping | None:
        """Return the operation's resolved request body, if it has one."""
        if "requestBody" not in operation:
            return None
        return _mapping(self.resolve(operation["requestBody"]), f"{self.label}: 'requestBody'")

    def responses(self, operation: Mapping) -> dict[str, Mapping]:
        """Map each status code of the operation to its resolved response."""
        declared = _mapping(operation.get("responses", {}), f"{self.label}: 'responses'")
        result: dict[str, Mapping] = {}
        for raw_status, response in declared.items():
            # YAML loaders turn unquoted status codes into integers.
            status = str(raw_status)
            if status.startswith("x-"):
                continue
            if not _STATUS.fullmatch(status):
                raise ValueError(f"{self.label}: invalid response status code {raw_status!r}")
            if status in result:
                raise ValueError(f"{self.label}: response status code {status} is declared twice")
            result[status] = _mapping(self.resolve(response), f"{self.label}: response {status}")
        return result

    def content(self, owner: Mapping) -> dict[str, list[object]]:
        """Map each media type in ``owner['content']`` to its schemas."""
        declared = _mapping(owner.get("content", {}), f"{self.label}: 'content'")
        result: dict[str, list[object]] = {}
        for media_type, node in declared.items():
            where = f"{self.label}: media type {media_type!r}"
            if not isinstance(media_type, str):
                raise ValueError(f"{where} must be a string")
            result[media_type] = self.schemas(_mapping(node, where))
        return result

    @staticmethod
    def schemas(owner: Mapping) -> list[object]:
        """Return ``owner['schema']`` as a list, empty when there is none."""
        return [owner["schema"]] if "schema" in owner else []

    def flatten(self, schemas: Sequence[object]) -> list[Mapping]:
        """Expand ``$ref`` and ``allOf`` into the distinct schemas that apply.

        The original objects are returned, so their identities can be used to
        recognize a recursive schema.
        """
        where = f"{self.label}: schema"
        pending = list(reversed(schemas))
        seen: set[int] = set()
        flat: list[Mapping] = []
        while pending:
            raw = pending.pop()
            if raw is True:
                continue
            node = _NEVER if raw is False else _mapping(raw, where)
            if id(node) in seen:
                continue
            seen.add(id(node))
            if "$ref" in node:
                self.resolve(node)
                pending.append(self.lookup(node["$ref"]))
                if self.is_30:
                    # OpenAPI 3.0 ignores the siblings of $ref; 3.1 applies them.
                    continue
            flat.append(node)
            pending.extend(reversed(_array(node.get("allOf", []), f"{where} 'allOf'")))
        return flat

    def merge(self, flat: Sequence[Mapping], hidden_flag: str) -> _Schema:
        """Combine flattened schemas, dropping properties marked ``hidden_flag``."""
        where = f"{self.label}: schema"
        merged = _Schema()
        for node in flat:
            merged.types = _common_types(merged.types, self._types(node))
            if "enum" in node:
                values = {
                    _enum_key(value, where): value
                    for value in _array(node["enum"], f"{where} 'enum'")
                }
                if merged.enum is not None:
                    values = {key: values[key] for key in values if key in merged.enum}
                merged.enum = values
            properties = _mapping(node.get("properties", {}), f"{where} 'properties'")
            for name, child in properties.items():
                if not isinstance(name, str):
                    raise ValueError(f"{where} property name {name!r} must be a string")
                merged.properties.setdefault(name, []).append(child)
            for name in _array(node.get("required", []), f"{where} 'required'"):
                if not isinstance(name, str):
                    raise ValueError(f"{where} 'required' must list strings, got {name!r}")
                merged.required.add(name)
            if "items" in node:
                merged.items.append(node["items"])
            additional = node.get("additionalProperties", True)
            if additional is False:
                merged.closed = True
            elif additional is not True:
                merged.additional.append(additional)

        if merged.types == _ANY_TYPE and (merged.properties or merged.items):
            merged.types = frozenset({"object" if merged.properties else "array"})
        for name in list(merged.properties):
            if any(part.get(hidden_flag) is True for part in self.flatten(merged.properties[name])):
                del merged.properties[name]
                merged.required.discard(name)
        return merged

    def _types(self, node: Mapping) -> frozenset[str]:
        """Return the types that one schema's ``type`` and ``nullable`` accept."""
        if "type" not in node:
            return _ANY_TYPE
        declared = node["type"]
        names = declared if isinstance(declared, list) else [declared]
        for name in names:
            if not isinstance(name, str) or name not in _TYPE_NAMES:
                raise ValueError(f"{self.label}: schema has invalid type {name!r}")
        types = set(names)
        if self.is_30 and node.get("nullable") is True:
            types.add("null")
        if "number" in types:
            types.discard("integer")
        return frozenset(types)


class _OperationComparer:
    """Collects the changes of one operation present in both documents."""

    def __init__(self, base: _Document, candidate: _Document, path: str, method: str) -> None:
        self.base = base
        self.candidate = candidate
        self.path = path
        self.method = method
        self.changes: list[ApiChange] = []

    def _add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(
            ApiChange(self.path, self.method, location, kind, breaking, message)
        )

    def compare(
        self, base: tuple[Mapping, Mapping], candidate: tuple[Mapping, Mapping]
    ) -> list[ApiChange]:
        """Compare two ``(path item, operation)`` pairs."""
        self._compare_parameters(
            self.base.parameters(*base), self.candidate.parameters(*candidate)
        )
        self._compare_bodies(
            self.base.request_body(base[1]), self.candidate.request_body(candidate[1])
        )
        self._compare_responses(
            self.base.responses(base[1]), self.candidate.responses(candidate[1])
        )
        return self.changes

    def _compare_parameters(
        self,
        old: Mapping[tuple[str, str], _Parameter],
        new: Mapping[tuple[str, str], _Parameter],
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            place, name = key
            location = f"/parameters/{place}/{_escape(name)}"
            what = f"{place} parameter {name!r}"
            if key not in new:
                self._add(location, "parameter_removed", False, f"{what} was removed")
                continue
            after = new[key]
            if key not in old:
                word = "required" if after.required else "optional"
                self._add(
                    location, f"{word}_parameter_added", after.required,
                    f"{word} {what} was added",
                )
                continue
            before = old[key]
            self._compare_required(location, "parameter", what, before.required, after.required)
            if "content" in before.definition or "content" in after.definition:
                self._compare_content(location, before.definition, after.definition, True)
            else:
                self._compare_schemas(
                    f"{location}/schema",
                    self.base.schemas(before.definition),
                    self.candidate.schemas(after.definition),
                    True,
                )

    def _compare_required(
        self, location: str, subject: str, what: str, before: bool, after: bool,
        request: bool = True,
    ) -> None:
        """Report a change of a kept element between required and optional."""
        if before != after:
            word = "required" if after else "optional"
            self._add(location, f"{subject}_became_{word}", after == request, f"{what} became {word}")

    def _compare_bodies(self, old: Mapping | None, new: Mapping | None) -> None:
        location = "/requestBody"
        if new is None:
            if old is not None:
                self._add(location, "body_removed", True, "request body was removed")
            return
        required = _is_required(new, f"{self.candidate.label}: 'requestBody'")
        if old is None:
            word = "required" if required else "optional"
            self._add(location, f"{word}_body_added", required, f"{word} request body was added")
            return
        was_required = _is_required(old, f"{self.base.label}: 'requestBody'")
        self._compare_required(location, "body", "request body", was_required, required)
        self._compare_content(location, old, new, True)

    def _compare_responses(self, old: Mapping[str, Mapping], new: Mapping[str, Mapping]) -> None:
        for status in sorted(old.keys() | new.keys()):
            location = f"/responses/{status}"
            if status not in new:
                self._add(location, "status_removed", True, f"response {status} was removed")
            elif status not in old:
                self._add(location, "status_added", False, f"response {status} was added")
            else:
                self._compare_content(location, old[status], new[status], False)

    def _compare_content(self, location: str, old: Mapping, new: Mapping, request: bool) -> None:
        before, after = self.base.content(old), self.candidate.content(new)
        for media_type in sorted(before.keys() | after.keys()):
            place = f"{location}/content/{_escape(media_type)}"
            if media_type not in after:
                self._add(
                    place, "media_type_removed", True, f"media type {media_type} was removed"
                )
            elif media_type not in before:
                self._add(place, "media_type_added", False, f"media type {media_type} was added")
            else:
                self._compare_schemas(
                    f"{place}/schema", before[media_type], after[media_type], request
                )

    def _compare_schemas(
        self,
        location: str,
        old: Sequence[object],
        new: Sequence[object],
        request: bool,
        active: frozenset[tuple[tuple[int, ...], tuple[int, ...]]] = frozenset(),
    ) -> None:
        """Compare two schemas; ``active`` holds the pairs being compared above."""
        old_flat, new_flat = self.base.flatten(old), self.candidate.flatten(new)
        pair = (tuple(map(id, old_flat)), tuple(map(id, new_flat)))
        if pair in active:
            return
        active |= {pair}
        hidden_flag = "readOnly" if request else "writeOnly"
        before = self.base.merge(old_flat, hidden_flag)
        after = self.candidate.merge(new_flat, hidden_flag)

        if before.types != after.types:
            compatible = (
                _covers(after.types, before.types)
                if request
                else _covers(before.types, after.types)
            )
            self._add(
                location, "type_changed", not compatible,
                f"type changed from {_describe_types(before.types)}"
                f" to {_describe_types(after.types)}",
            )
            if not _common_types(before.types, after.types):
                return
        self._compare_enums(location, before.enum, after.enum, request)
        self._compare_properties(location, before, after, request, active)
        if before.items or after.items:
            self._compare_schemas(f"{location}/items", before.items, after.items, request, active)
        if before.closed != after.closed:
            word = "denied" if after.closed else "allowed"
            self._add(
                location, f"extra_properties_{word}", after.closed and request,
                f"undeclared properties are now {word}",
            )
        elif not after.closed and (before.additional or after.additional):
            self._compare_schemas(
                f"{location}/additionalProperties",
                before.additional, after.additional, request, active,
            )

    def _compare_enums(
        self,
        location: str,
        old: Mapping[str, object] | None,
        new: Mapping[str, object] | None,
        request: bool,
    ) -> None:
        if old is None and new is None:
            return
        if old is None:
            self._add(
                location, "enum_narrowed", True,
                f"values are now restricted to {', '.join(sorted(new or ())) or 'nothing'}",
            )
        elif new is None:
            self._add(location, "enum_widened", not request, "values are no longer restricted")
        else:
            removed, added = sorted(old.keys() - new.keys()), sorted(new.keys() - old.keys())
            if removed:
                self._add(
                    location, "enum_narrowed", True, f"enum values removed: {', '.join(removed)}"
                )
            if added:
                self._add(
                    location, "enum_widened", not request, f"enum values added: {', '.join(added)}"
                )

    def _compare_properties(
        self,
        location: str,
        old: _Schema,
        new: _Schema,
        request: bool,
        active: frozenset[tuple[tuple[int, ...], tuple[int, ...]]],
    ) -> None:
        # ``required`` may also name properties that are not declared.
        for name in sorted(old.properties.keys() | new.properties.keys() | old.required | new.required):
            place = f"{location}/properties/{_escape(name)}"
            what = f"{'request' if request else 'response'} property {name!r}"
            was_required, required = name in old.required, name in new.required
            if name in new.properties and name not in old.properties:
                if request and required and not was_required:
                    self._add(
                        place, "required_property_added", True, f"required {what} was added"
                    )
                else:
                    self._add(place, "property_added", False, f"{what} was added")
                continue
            if name in old.properties and name not in new.properties:
                self._add(
                    place, "property_removed", not request or new.closed, f"{what} was removed"
                )
                # A client can still be obliged to send a property that is no longer declared.
                if not required:
                    continue
            self._compare_required(place, "property", what, was_required, required, request)
            if name in old.properties and name in new.properties:
                self._compare_schemas(
                    place, old.properties[name], new.properties[name], request, active
                )


def _sort_key(change: ApiChange) -> tuple[str, int, str, str]:
    """Order changes by path, method, location and kind."""
    return change.path, HTTP_METHODS.index(change.method), change.location, change.kind


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare two OpenAPI 3.x documents.

    Args:
        base: The published document, as a parsed mapping.
        candidate: The proposed document, as a parsed mapping.

    Returns:
        The sorted changes from ``base`` to ``candidate`` and the
        ``has_breaking_changes`` verdict.  The inputs are not modified.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document is not OpenAPI 3.x, a compared part of it
            is malformed, or a ``$ref`` is external, unresolved or circular.
    """
    old_document = _Document(base, "base")
    new_document = _Document(candidate, "candidate")
    old, new = old_document.operations(), new_document.operations()
    changes: list[ApiChange] = []
    for key in sorted(old.keys() | new.keys()):
        path, method = key
        route = f"{method.upper()} {path}"
        if key not in new:
            changes.append(
                ApiChange(path, method, "", "endpoint_removed", True, f"{route} was removed")
            )
        elif key not in old:
            changes.append(
                ApiChange(path, method, "", "endpoint_added", False, f"{route} was added")
            )
        else:
            comparer = _OperationComparer(old_document, new_document, path, method)
            changes.extend(comparer.compare(old[key], new[key]))
    return OpenApiDiff(tuple(sorted(changes, key=_sort_key)))
