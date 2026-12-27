"""Compare two OpenAPI 3.x documents and classify every change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes the ``base`` and
``candidate`` documents as mappings and returns an :class:`OpenApiDiff`: a
sorted tuple of :class:`ApiChange` records plus the ``has_breaking_changes``
gate verdict.

What is compared, and what breaks an existing client:

* **Endpoints** -- a removed path or HTTP method is breaking, an added one is
  not.  Paths are matched by their exact key, so renaming a template parameter
  is a removed path plus an added one.
* **Parameters** -- a new required parameter, or one that became required, is
  breaking.  New optional, relaxed and removed parameters are not.
* **Request bodies** -- a body or field that is newly required, or a removed
  media type, is breaking.  New optional fields are not.  A removed field is
  breaking only when the candidate forbids additional properties.
* **Responses** -- a removed status code, media type or property is breaking,
  as is a property that is no longer guaranteed.  Additions are not.
* **Enums** -- a narrowed enum is breaking everywhere.  A widened enum is
  breaking in responses only, where clients meet values they do not know.
* **Types** -- losing an accepted type is breaking in requests; gaining a
  possible type is breaking in responses.

Schemas are compared recursively through ``properties``, ``items``,
``additionalProperties``, ``allOf``, ``oneOf`` and ``anyOf``.  Local ``$ref``
pointers are resolved and recursive schemas are unrolled once.  ``readOnly``
properties are ignored in requests and ``writeOnly`` ones in responses.  Other
keywords (such as ``pattern``, ``maximum`` or ``not``), response headers,
callbacks and security are outside the supported subset.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import NamedTuple
from urllib.parse import unquote

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_PARAMETER_LOCATIONS = ("cookie", "header", "path", "query")
_SCHEMA_TYPES = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)
_STATUS_CODE = re.compile(r"[1-5](?:[0-9]{2}|XX)|default")
_VERSION = re.compile(r"3\.[0-9]+(?:\.[0-9]+.*)?")

# Stand-ins for the boolean schemas ``true`` and ``false``.  They are shared
# objects because schemas are recognised by identity while walking cycles.
_ANYTHING: Mapping[str, object] = {}
_NOTHING: Mapping[str, object] = {"enum": []}

#: The schema objects that apply together at one position (``allOf`` flattened).
_Leaves = tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``None`` for a change to a
    whole path.  ``location`` names the changed element inside the operation,
    for example ``requestBody[application/json].address.zip``, and is empty
    when the path or operation itself changed.
    """

    path: str
    method: str | None
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return the record as a JSON-serialisable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two OpenAPI documents."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Whether at least one change is breaking."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        """Return the verdict and records as a JSON-serialisable dictionary."""
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Finding(NamedTuple):
    """A change inside one operation, before its path and method are attached."""

    location: str
    kind: str
    breaking: bool
    detail: str


def _nest(prefix: str, findings: list[_Finding]) -> list[_Finding]:
    """Return ``findings`` with ``prefix`` prepended to their locations."""
    return [finding._replace(location=prefix + finding.location) for finding in findings]


class _Document:
    """A validated OpenAPI document that can resolve its local references."""

    def __init__(self, root: object, label: str) -> None:
        if not isinstance(root, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(root).__name__}")
        version = root.get("openapi")
        if not isinstance(version, str) or not _VERSION.fullmatch(version):
            raise ValueError(f"{label}: 'openapi' must be a 3.x version string, got {version!r}")
        self.root = root
        self.label = label
        # OpenAPI 3.0 ignores the siblings of a schema $ref; later versions apply them.
        self.ref_siblings_apply = version.split(".")[1] != "0"

    def error(self, message: str) -> ValueError:
        """Build the exception for malformed content in this document."""
        return ValueError(f"{self.label}: {message}")

    def mapping(self, value: object, what: str) -> Mapping[str, object]:
        """Return ``value`` if it is a string-keyed mapping; ``None`` means empty."""
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise self.error(f"{what} must be an object, got {type(value).__name__}")
        for key in value:
            if not isinstance(key, str):
                raise self.error(f"{what} has a non-string key {key!r}")
        return value

    def flag(self, node: Mapping[str, object], key: str, what: str) -> bool:
        """Return the optional boolean ``key`` of ``node``, false by default."""
        value = node.get(key, False)
        if not isinstance(value, bool):
            raise self.error(f"{what}: {key!r} must be a boolean, got {value!r}")
        return value

    def _lookup(self, ref: object) -> object:
        """Return the node that the local JSON pointer ``ref`` names."""
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise self.error(f"only local $ref pointers are supported, got {ref!r}")
        node: object = self.root
        for raw in ref[2:].split("/"):
            token = unquote(raw).replace("~1", "/").replace("~0", "~")
            if isinstance(node, Mapping) and token in node:
                node = node[token]
            elif isinstance(node, list) and token.isdecimal() and int(token) < len(node):
                node = node[int(token)]
            else:
                raise self.error(f"unresolved $ref {ref!r}")
        return node

    def chain(self, node: object) -> list[object]:
        """Follow ``$ref`` from ``node``; return every node met, target last."""
        met = [node]
        refs: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            node = self._lookup(ref)
            if ref in refs:
                raise self.error(f"circular $ref {ref!r}")
            refs.add(ref)
            met.append(node)
        return met

    def resolved(self, node: object, what: str) -> Mapping[str, object]:
        """Return the object that ``node`` is or refers to."""
        return self.mapping(self.chain(node)[-1], what)

    def paths(self) -> dict[str, Mapping[str, object]]:
        """Return the path items by path, without specification extensions."""
        items: dict[str, Mapping[str, object]] = {}
        for path, item in self.mapping(self.root.get("paths"), "'paths'").items():
            if path.startswith("x-"):
                continue
            if not path.startswith("/"):
                raise self.error(f"path {path!r} must start with '/'")
            what = f"path item {path!r}"
            # Fields next to a path item $ref override the referenced ones.
            merged: dict[str, object] = {}
            for node in reversed(self.chain(item)):
                merged.update(self.mapping(node, what))
            items[path] = merged
        return items

    def operations(
        self, item: Mapping[str, object], path: str
    ) -> dict[str, Mapping[str, object]]:
        """Return the operations of path ``item`` by HTTP method."""
        return {
            method: self.mapping(item[method], f"operation {method.upper()} {path}")
            for method in HTTP_METHODS
            if method in item
        }

    def parameters(self, declared: object) -> dict[tuple[str, str], Mapping[str, object]]:
        """Return the declared parameters by location and name."""
        if declared is None:
            return {}
        if not isinstance(declared, list):
            raise self.error(f"'parameters' must be an array, got {type(declared).__name__}")
        result: dict[tuple[str, str], Mapping[str, object]] = {}
        for entry in declared:
            parameter = self.resolved(entry, "parameter")
            name, place = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or place not in _PARAMETER_LOCATIONS:
                raise self.error(
                    f"parameter needs a string 'name' and an 'in' of "
                    f"{', '.join(_PARAMETER_LOCATIONS)}; got name={name!r}, in={place!r}"
                )
            # HTTP header names are case-insensitive.
            key = (place, name.lower() if place == "header" else name)
            if key in result:
                raise self.error(f"duplicate {place} parameter {name!r}")
            result[key] = parameter
        return result

    def responses(self, operation: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
        """Return the responses of ``operation`` by status code."""
        declared = operation.get("responses")
        if declared is None:
            return {}
        if not isinstance(declared, Mapping):
            raise self.error(f"'responses' must be an object, got {type(declared).__name__}")
        result: dict[str, Mapping[str, object]] = {}
        for code, response in declared.items():
            status = str(code)  # YAML loaders produce integer status codes.
            if status.startswith("x-"):
                continue
            if not _STATUS_CODE.fullmatch(status):
                raise self.error(f"invalid response status code {code!r}")
            result[status] = self.resolved(response, f"response {status}")
        return result

    def content(self, holder: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
        """Return the media type objects of a body, response or parameter."""
        return {
            media: self.mapping(entry, f"media type {media!r}")
            for media, entry in self.mapping(holder.get("content"), "'content'").items()
        }

    def leaves(self, *schemas: object) -> _Leaves:
        """Flatten ``$ref`` and ``allOf`` into the schema objects that all apply."""
        found: dict[int, Mapping[str, object]] = {}
        pending = list(reversed(schemas))
        while pending:
            chain = self.chain(pending.pop())
            for node in chain if self.ref_siblings_apply else chain[-1:]:
                if isinstance(node, bool):
                    node = _ANYTHING if node else _NOTHING
                if not isinstance(node, Mapping):
                    raise self.error(f"schema must be an object, got {node!r}")
                if id(node) not in found:
                    found[id(node)] = node
                    pending.extend(reversed(self.subschemas(node, "allOf")))
        return tuple(found.values())

    def subschemas(self, node: Mapping[str, object], keyword: str) -> list[object]:
        """Return the schemas listed under a composition ``keyword``."""
        value = node.get(keyword, [])
        if not isinstance(value, list):
            raise self.error(f"{keyword!r} must be an array, got {type(value).__name__}")
        return value


@dataclass(frozen=True)
class _Schema:
    """The comparable constraints that a set of leaves puts on a value.

    ``None`` for ``types`` or ``enum`` means unconstrained.  ``variants`` maps
    ``oneOf``/``anyOf`` to their alternatives by reference or position.
    """

    types: frozenset[str] | None
    enum: frozenset[str] | None
    properties: dict[str, _Leaves]
    required: frozenset[str]
    items: _Leaves
    extra: _Leaves
    closed: bool
    variants: dict[str, dict[str, _Leaves]]


def _narrow(current: frozenset[str] | None, allowed: frozenset[str]) -> frozenset[str]:
    """Intersect an optional constraint with another one."""
    return allowed if current is None else current & allowed


def _leaf_types(document: _Document, leaf: Mapping[str, object]) -> frozenset[str] | None:
    """Return the types that ``leaf`` allows; ``number`` includes ``integer``."""
    declared = leaf.get("type")
    if declared is None:
        if "properties" in leaf:
            return frozenset({"object"})
        return frozenset({"array"}) if "items" in leaf else None
    names = declared if isinstance(declared, list) else [declared]
    for name in names:
        if not isinstance(name, str) or name not in _SCHEMA_TYPES:
            raise document.error(f"unknown schema type {name!r}")
    types = set(names)
    if "number" in types:
        types.add("integer")
    if document.flag(leaf, "nullable", "schema"):
        types.add("null")
    return frozenset(types)


def _leaf_enum(document: _Document, leaf: Mapping[str, object]) -> frozenset[str] | None:
    """Return the values that ``leaf`` allows, encoded as canonical JSON."""
    if "const" in leaf:
        values: object = [leaf["const"]]
    elif "enum" in leaf:
        values = leaf["enum"]
    else:
        return None
    if not isinstance(values, list):
        raise document.error(f"'enum' must be an array, got {type(values).__name__}")
    # JSON text keeps 1, true and "1" apart; str covers dates from YAML loaders.
    return frozenset(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str) for value in values
    )


def _read_schema(document: _Document, leaves: _Leaves, hidden_flag: str) -> _Schema:
    """Combine ``leaves``, dropping the properties marked with ``hidden_flag``."""
    types: frozenset[str] | None = None
    enum: frozenset[str] | None = None
    declared: dict[str, list[object]] = {}
    required: set[str] = set()
    items: list[object] = []
    extra: list[object] = []
    closed = False
    variants: dict[str, dict[str, _Leaves]] = {"anyOf": {}, "oneOf": {}}

    for leaf in leaves:
        leaf_types = _leaf_types(document, leaf)
        if leaf_types is not None:
            types = _narrow(types, leaf_types)
        leaf_enum = _leaf_enum(document, leaf)
        if leaf_enum is not None:
            enum = _narrow(enum, leaf_enum)
        for name, schema in document.mapping(leaf.get("properties"), "'properties'").items():
            declared.setdefault(name, []).append(schema)
        names = leaf.get("required", [])
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise document.error(f"schema 'required' must be an array of strings, got {names!r}")
        required.update(names)
        if "items" in leaf:
            items.append(leaf["items"])
        additional = leaf.get("additionalProperties", True)
        if additional is False:
            closed = True
        elif additional is not True:
            extra.append(additional)
        for keyword, alternatives in variants.items():
            for index, schema in enumerate(document.subschemas(leaf, keyword)):
                is_ref = isinstance(schema, Mapping) and "$ref" in schema
                key = str(schema["$ref"]) if is_ref else str(index)
                alternatives[key] = alternatives.get(key, ()) + document.leaves(schema)

    properties: dict[str, _Leaves] = {}
    for name in sorted(declared.keys() | required):
        property_leaves = document.leaves(*declared.get(name, [_ANYTHING]))
        if any(document.flag(leaf, hidden_flag, "schema") for leaf in property_leaves):
            required.discard(name)
        else:
            properties[name] = property_leaves
    return _Schema(
        types=types,
        enum=enum,
        properties=properties,
        required=frozenset(required),
        items=document.leaves(*items or [_ANYTHING]),
        extra=document.leaves(*extra or [_ANYTHING]),
        closed=closed,
        variants=variants,
    )


def _describe_types(types: frozenset[str] | None) -> str:
    """Render a type constraint for a message."""
    if types is None:
        return "any"
    shown = types - {"integer"} if "number" in types else types
    return "|".join(sorted(shown)) or "nothing"


class _SchemaComparer:
    """Compare the schemas of one request or response body.

    A pair of schemas is compared once and its findings are reused wherever
    the pair recurs, which keeps heavily shared component graphs tractable.
    While a pair is being compared it counts as unchanged, which ends cycles.
    Its changes are still reported at the position where it was entered.
    """

    def __init__(self, base: _Document, candidate: _Document, is_request: bool) -> None:
        self.base = base
        self.candidate = candidate
        self.is_request = is_request
        self.hidden_flag = "readOnly" if is_request else "writeOnly"
        self.known: dict[tuple[frozenset[int], frozenset[int]], list[_Finding]] = {}

    def compare(self, old_leaves: _Leaves, new_leaves: _Leaves) -> list[_Finding]:
        """Return the findings between two schemas, located relative to them."""
        key = (frozenset(map(id, old_leaves)), frozenset(map(id, new_leaves)))
        if key not in self.known:
            self.known[key] = []
            old = _read_schema(self.base, old_leaves, self.hidden_flag)
            new = _read_schema(self.candidate, new_leaves, self.hidden_flag)
            self.known[key] = self._compare_schemas(old, new)
        return self.known[key]

    def _compare_schemas(self, old: _Schema, new: _Schema) -> list[_Finding]:
        findings = self._types(old.types, new.types)
        if old.types is not None and new.types is not None and not old.types & new.types:
            return findings  # Nothing below a replaced type is comparable.
        findings += self._enums(old.enum, new.enum)
        findings += self._properties(old, new)
        findings += _nest("[]", self.compare(old.items, new.items))
        if old.closed != new.closed:
            verb = "no longer" if new.closed else "now"
            kind = "restricted" if new.closed else "relaxed"
            findings.append(
                _Finding(
                    "", f"additional_properties_{kind}", new.closed and self.is_request,
                    f"additional properties are {verb} allowed",
                )
            )
        elif not old.closed:
            findings += _nest(".*", self.compare(old.extra, new.extra))
        for keyword in sorted(old.variants):
            findings += self._variants(keyword, old.variants[keyword], new.variants[keyword])
        return findings

    def _types(
        self, old: frozenset[str] | None, new: frozenset[str] | None
    ) -> list[_Finding]:
        if old == new:
            return []
        old_types = _SCHEMA_TYPES if old is None else old
        new_types = _SCHEMA_TYPES if new is None else new
        breaking = bool(old_types - new_types if self.is_request else new_types - old_types)
        detail = f"type changed from {_describe_types(old)} to {_describe_types(new)}"
        return [_Finding("", "type_changed", breaking, detail)]

    def _enums(
        self, old: frozenset[str] | None, new: frozenset[str] | None
    ) -> list[_Finding]:
        if old == new:
            return []
        if old is None:
            allowed = ", ".join(sorted(new or ()))
            detail = f"values are now restricted to: {allowed}"
            return [_Finding("", "enum_narrowed", True, detail)]
        if new is None:
            detail = "values are no longer restricted to an enum"
            return [_Finding("", "enum_widened", not self.is_request, detail)]
        findings = []
        if old - new:
            detail = f"enum values removed: {', '.join(sorted(old - new))}"
            findings.append(_Finding("", "enum_narrowed", True, detail))
        if new - old:
            detail = f"enum values added: {', '.join(sorted(new - old))}"
            findings.append(_Finding("", "enum_widened", not self.is_request, detail))
        return findings

    def _properties(self, old: _Schema, new: _Schema) -> list[_Finding]:
        findings: list[_Finding] = []
        for name in sorted(old.properties.keys() | new.properties.keys()):
            location = f".{name}"
            was_required, is_required = name in old.required, name in new.required
            if name not in new.properties:
                breaking = new.closed or not self.is_request
                findings.append(
                    _Finding(location, "property_removed", breaking, "property was removed")
                )
                continue
            if name not in old.properties:
                need = "required" if is_required else "optional"
                findings.append(
                    _Finding(
                        location, "property_added", is_required and self.is_request,
                        f"{need} property was added",
                    )
                )
                continue
            if is_required and not was_required:
                findings.append(
                    _Finding(
                        location, "property_became_required", self.is_request,
                        "optional property became required",
                    )
                )
            elif was_required and not is_required:
                findings.append(
                    _Finding(
                        location, "property_became_optional", not self.is_request,
                        "required property became optional",
                    )
                )
            nested = self.compare(old.properties[name], new.properties[name])
            findings += _nest(location, nested)
        return findings

    def _variants(
        self, keyword: str, old: dict[str, _Leaves], new: dict[str, _Leaves]
    ) -> list[_Finding]:
        if bool(old) != bool(new):
            kind, verb = ("added", "now") if new else ("removed", "no longer")
            breaking = bool(new) == self.is_request
            detail = f"schema is {verb} constrained by {keyword}"
            return [_Finding("", f"composition_{kind}", breaking, detail)]
        findings: list[_Finding] = []
        for key in sorted(old.keys() | new.keys()):
            location = f"<{keyword} {key}>"
            if key not in new:
                detail = f"{keyword} alternative was removed"
                findings.append(_Finding(location, "variant_removed", self.is_request, detail))
            elif key not in old:
                detail = f"{keyword} alternative was added"
                findings.append(_Finding(location, "variant_added", not self.is_request, detail))
            else:
                findings += _nest(location, self.compare(old[key], new[key]))
        return findings


class _OperationComparer:
    """Compare the parameters, request body and responses of one operation."""

    def __init__(self, base: _Document, candidate: _Document) -> None:
        self.base = base
        self.candidate = candidate

    def _schemas(
        self, old: Mapping[str, object], new: Mapping[str, object], is_request: bool
    ) -> list[_Finding]:
        """Compare the ``schema`` fields of two parameters or media types."""
        return _SchemaComparer(self.base, self.candidate, is_request).compare(
            self.base.leaves(old.get("schema", _ANYTHING)),
            self.candidate.leaves(new.get("schema", _ANYTHING)),
        )

    def _content(
        self, old: Mapping[str, object], new: Mapping[str, object], is_request: bool
    ) -> list[_Finding]:
        """Compare the media types of two bodies, responses or parameters."""
        old_content, new_content = self.base.content(old), self.candidate.content(new)
        findings: list[_Finding] = []
        for media in sorted(old_content.keys() | new_content.keys()):
            location = f"[{media}]"
            if media not in new_content:
                detail = "media type was removed"
                findings.append(_Finding(location, "media_type_removed", True, detail))
            elif media not in old_content:
                detail = "media type was added"
                findings.append(_Finding(location, "media_type_added", False, detail))
            else:
                nested = self._schemas(old_content[media], new_content[media], is_request)
                findings += _nest(location, nested)
        return findings

    def _requirement(
        self, noun: str, was_required: bool | None, is_required: bool | None
    ) -> list[_Finding]:
        """Compare whether an input is required; ``None`` means it is absent."""
        if was_required == is_required:
            return []
        if is_required is None:
            change, detail = "removed", "was removed"
        elif was_required is None:
            change, detail = "added", f"was added as {'required' if is_required else 'optional'}"
        else:
            change = "became_required" if is_required else "became_optional"
            detail = change.replace("_", " ")
        text = f"{noun.replace('_', ' ')} {detail}"
        return [_Finding("", f"{noun}_{change}", is_required is True, text)]

    def parameters(
        self,
        old: dict[tuple[str, str], Mapping[str, object]],
        new: dict[tuple[str, str], Mapping[str, object]],
    ) -> list[_Finding]:
        """Compare the effective parameters of the operation."""

        def required(
            document: _Document, parameter: Mapping[str, object] | None
        ) -> bool | None:
            if parameter is None:
                return None
            flag = document.flag(parameter, "required", f"parameter {parameter['name']!r}")
            return flag or parameter["in"] == "path"

        findings: list[_Finding] = []
        for key in sorted(old.keys() | new.keys()):
            before, after = old.get(key), new.get(key)
            found = self._requirement(
                "parameter", required(self.base, before), required(self.candidate, after)
            )
            if before is not None and after is not None:
                found += self._schemas(before, after, is_request=True)
                found += self._content(before, after, is_request=True)
            findings += _nest(f"parameters[{key[0]}:{key[1]}]", found)
        return findings

    def request_body(
        self, old_operation: Mapping[str, object], new_operation: Mapping[str, object]
    ) -> list[_Finding]:
        """Compare the request bodies of the operation."""

        def read(
            document: _Document, operation: Mapping[str, object]
        ) -> tuple[bool | None, Mapping[str, object]]:
            if operation.get("requestBody") is None:
                return None, {}
            body = document.resolved(operation["requestBody"], "'requestBody'")
            return document.flag(body, "required", "'requestBody'"), body

        was_required, old = read(self.base, old_operation)
        is_required, new = read(self.candidate, new_operation)
        findings = self._requirement("request_body", was_required, is_required)
        if was_required is not None and is_required is not None:
            findings += self._content(old, new, is_request=True)
        return _nest("requestBody", findings)

    def responses(
        self, old_operation: Mapping[str, object], new_operation: Mapping[str, object]
    ) -> list[_Finding]:
        """Compare the responses of the operation by status code."""
        old = self.base.responses(old_operation)
        new = self.candidate.responses(new_operation)
        findings: list[_Finding] = []
        for status in sorted(old.keys() | new.keys()):
            location = f"responses[{status}]"
            if status not in new:
                detail = "response status was removed"
                findings.append(_Finding(location, "response_removed", True, detail))
            elif status not in old:
                detail = "response status was added"
                findings.append(_Finding(location, "response_added", False, detail))
            else:
                nested = self._content(old[status], new[status], is_request=False)
                findings += _nest(location, nested)
        return findings


def _compare_path(
    base: _Document,
    candidate: _Document,
    path: str,
    old_item: Mapping[str, object],
    new_item: Mapping[str, object],
) -> list[ApiChange]:
    """Compare the operations of a path that both documents declare."""
    old_operations = base.operations(old_item, path)
    new_operations = candidate.operations(new_item, path)
    old_shared = base.parameters(old_item.get("parameters"))
    new_shared = candidate.parameters(new_item.get("parameters"))
    comparer = _OperationComparer(base, candidate)
    changes: list[ApiChange] = []
    for method in HTTP_METHODS:
        old, new = old_operations.get(method), new_operations.get(method)
        route = f"{method.upper()} {path}"
        if old is None and new is None:
            continue
        if new is None:
            message = f"{route}: operation was removed"
            changes.append(ApiChange(path, method, "", "operation_removed", True, message))
            continue
        if old is None:
            message = f"{route}: operation was added"
            changes.append(ApiChange(path, method, "", "operation_added", False, message))
            continue
        findings = comparer.parameters(
            {**old_shared, **base.parameters(old.get("parameters"))},
            {**new_shared, **candidate.parameters(new.get("parameters"))},
        )
        findings += comparer.request_body(old, new)
        findings += comparer.responses(old, new)
        changes += [
            ApiChange(
                path, method, found.location, found.kind, found.breaking,
                f"{route} {found.location}: {found.detail}",
            )
            for found in findings
        ]
    return changes


def _sort_key(change: ApiChange) -> tuple[str, int, str, str, str]:
    """Order changes by path, method, location and kind."""
    method = -1 if change.method is None else HTTP_METHODS.index(change.method)
    return (change.path, method, change.location, change.kind, change.message)


def compare_openapi(base: Mapping[str, object], candidate: Mapping[str, object]) -> OpenApiDiff:
    """Compare two OpenAPI 3.x documents.

    Args:
        base: The published document that existing clients rely on.
        candidate: The proposed document.

    Returns:
        The changes sorted by path, method in :data:`HTTP_METHODS` order,
        location and kind, with the ``has_breaking_changes`` verdict.  The
        result depends only on the documents' contents, not on key order.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document is not OpenAPI 3.x, a compared element is
            malformed, or a ``$ref`` is external, circular or unresolvable.
    """
    old_document = _Document(base, "base")
    new_document = _Document(candidate, "candidate")
    old_paths, new_paths = old_document.paths(), new_document.paths()
    changes: list[ApiChange] = []
    for path in old_paths.keys() | new_paths.keys():
        if path not in new_paths:
            message = f"{path}: path was removed"
            changes.append(ApiChange(path, None, "", "path_removed", True, message))
        elif path not in old_paths:
            message = f"{path}: path was added"
            changes.append(ApiChange(path, None, "", "path_added", False, message))
        else:
            changes += _compare_path(
                old_document, new_document, path, old_paths[path], new_paths[path]
            )
    return OpenApiDiff(tuple(sorted(changes, key=_sort_key)))
