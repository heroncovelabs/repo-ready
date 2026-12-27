"""Compare two OpenAPI 3.x documents and classify every API change.

Pure standard library.  :func:`diff_openapi` compares a base document with a
candidate and returns an :class:`OpenApiDiff`: the sorted changes, each marked
breaking or non-breaking, and the ``has_breaking_changes`` gate verdict.

Classification
--------------

===============================  =================  =================
Change                           In a request       In a response
===============================  =================  =================
path, operation removed          breaking           breaking
path, operation added            non-breaking       non-breaking
required parameter added         breaking           --
optional parameter added         non-breaking       --
parameter removed                non-breaking       --
status code removed              --                 breaking
status code added                --                 non-breaking
media type removed               breaking           breaking
media type added                 non-breaking       non-breaking
required property added          breaking           non-breaking
optional property added          non-breaking       non-breaking
property became required         breaking           non-breaking
property became optional         non-breaking       breaking
property removed                 non-breaking [1]_  breaking
enum narrowed                    breaking           breaking
enum widened                     non-breaking       breaking [2]_
type narrowed                    breaking           non-breaking
type widened                     non-breaking       breaking
``oneOf``/``anyOf`` variant out  breaking           non-breaking
``oneOf``/``anyOf`` variant in   non-breaking       breaking
===============================  =================  =================

.. [1] Breaking when the candidate sets ``additionalProperties: false``,
   because a client that still sends the property is then rejected.
.. [2] An existing client may receive a value it does not know.

Parameter schemas follow the request column.  A request body that is removed,
added as required or made required is breaking.  Adding or dropping a whole
``oneOf``/``anyOf`` is always breaking, since compatibility cannot be shown.

Supported subset
----------------

Schemas are compared through ``type``, ``nullable``, ``enum``, ``const``,
``properties``, ``required``, ``items``, ``additionalProperties``, ``allOf``
(merged), ``oneOf`` and ``anyOf``.  ``readOnly`` properties are ignored in
requests and ``writeOnly`` ones in responses.  Other keywords (``format``,
``pattern``, numeric bounds and so on), response headers, security, callbacks
and webhooks are not compared.  Only local ``$ref`` pointers are resolved.

Paths are matched by their exact key, so renaming a template parameter is a
removed and an added path.  A recursive schema is reported once per parameter,
request body or response media type, at its shallowest location.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from urllib.parse import unquote

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "diff_openapi"]

#: Keys of a path item that declare operations (``query`` is OpenAPI 3.2).
HTTP_METHODS = (
    "delete", "get", "head", "options", "patch", "post", "put", "query", "trace",
)

_JSON_TYPES = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)
_STATUS = re.compile(r"[1-5](?:[0-9]{2}|XX)|default")
_PLAIN_NAME = re.compile(r"[\w-]+")

#: Stand-in for the boolean schema ``false``, which accepts no type at all.
_NEVER: Mapping = {"type": []}

#: A schema as the distinct objects that all apply to it, once ``$ref`` and
#: ``allOf`` are expanded.  The empty view accepts anything.
_View = tuple[Mapping, ...]
_NodeKey = tuple[bool, tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, empty for a whole path.
    ``location`` is the place inside the operation, for example
    ``requestBody[application/json].user.tags[]``, empty for the operation.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return the change as a JSON-serialisable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        """Return the diff as a JSON-serialisable dictionary."""
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass(frozen=True)
class _Finding:
    """A schema difference, located relative to the schema it was found in."""

    suffix: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class _Node:
    """The comparison of one pair of schemas, without their subschemas."""

    findings: tuple[_Finding, ...]
    children: tuple[tuple[str, _View, _View], ...]


@dataclass(frozen=True)
class _Parameter:
    """An operation parameter after ``$ref`` resolution."""

    required: bool
    schema: _View
    content: dict[str, _View]


def _merge(views: Iterable[_View]) -> _View:
    """Combine views that all apply, keeping each schema object once."""
    return tuple({id(part): part for view in views for part in view}.values())


def _canonical(value: object) -> str:
    """Return a stable text for a JSON value that keeps ``1`` and ``true`` apart."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _segment(name: str) -> str:
    """Return the location segment of a property, quoting unusual names."""
    if _PLAIN_NAME.fullmatch(name):
        return f".{name}"
    return f"[{json.dumps(name, ensure_ascii=False)}]"


def _covers(outer: frozenset[str] | None, inner: frozenset[str] | None) -> bool:
    """Tell whether every type in ``inner`` is accepted by ``outer``."""
    if outer is None:
        return True
    if inner is None:
        return False
    return all(
        name in outer or (name == "integer" and "number" in outer) for name in inner
    )


def _describe(types: frozenset[str] | None) -> str:
    """Return a readable, stable name for a set of types."""
    if types is None:
        return "any"
    return "|".join(sorted(types)) or "nothing"


class _Document:
    """Validated, ``$ref``-aware access to one OpenAPI document."""

    def __init__(self, root: object, label: str) -> None:
        if not isinstance(root, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(root).__name__}")
        version = root.get("openapi")
        if not isinstance(version, str) or not version.startswith("3."):
            raise ValueError(f"{label}: 'openapi' must be a 3.x version, got {version!r}")
        self._root = root
        self._label = label
        self._ref_hides_siblings = version.startswith("3.0")

    def _error(self, message: str) -> ValueError:
        return ValueError(f"{self._label}: {message}")

    def _pointer(self, ref: object) -> object:
        """Return the node that a local ``$ref`` names."""
        if not isinstance(ref, str) or not (ref == "#" or ref.startswith("#/")):
            raise self._error(f"only local $ref pointers are supported, got {ref!r}")
        node: object = self._root
        for raw in ref.split("/")[1:]:
            token = unquote(raw).replace("~1", "/").replace("~0", "~")
            if isinstance(node, Mapping) and token in node:
                node = node[token]
            elif isinstance(node, list) and token.isdecimal() and int(token) < len(node):
                node = node[int(token)]
            else:
                raise self._error(f"unresolved $ref {ref!r}")
        return node

    def _object(self, node: object, what: str) -> Mapping:
        """Follow ``$ref`` from ``node`` and require an object."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            node = self._pointer(ref)
            if ref in seen:
                raise self._error(f"circular $ref {ref!r}")
            seen.add(ref)
        if not isinstance(node, Mapping):
            raise self._error(f"{what} must be an object")
        return node

    def _child(self, node: Mapping, key: str) -> Mapping:
        """Return the object under ``key``, empty when it is absent."""
        value = node.get(key)
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise self._error(f"'{key}' must be an object")
        return value

    def _array(self, node: Mapping, key: str) -> list:
        """Return the array under ``key``, empty when it is absent."""
        value = node.get(key)
        if value is None:
            return []
        if not isinstance(value, list):
            raise self._error(f"'{key}' must be an array")
        return value

    def flag(self, node: Mapping, key: str) -> bool:
        """Return the boolean under ``key``, false when it is absent."""
        value = node.get(key, False)
        if not isinstance(value, bool):
            raise self._error(f"'{key}' must be a boolean, got {value!r}")
        return value

    def paths(self) -> dict[str, Mapping]:
        """Map each path to its path item, skipping ``x-`` extensions."""
        result: dict[str, Mapping] = {}
        for path, item in self._child(self._root, "paths").items():
            if isinstance(path, str) and path.startswith("x-"):
                continue
            if not isinstance(path, str) or not path.startswith("/"):
                raise self._error(f"path {path!r} must be a string starting with '/'")
            result[path] = self._object(item, f"path item {path!r}")
        return result

    def operations(self, item: Mapping) -> dict[str, Mapping]:
        """Map each HTTP method that a path item declares to its operation."""
        return {
            method: self._object(item[method], f"operation '{method}'")
            for method in HTTP_METHODS
            if item.get(method) is not None
        }

    def parameters(self, item: Mapping, operation: Mapping) -> dict[str, _Parameter]:
        """Map ``in:name`` to each parameter; operation ones override path ones."""
        result: dict[str, _Parameter] = {}
        for entry in [*self._array(item, "parameters"), *self._array(operation, "parameters")]:
            node = self._object(entry, "parameter")
            name, place = node.get("name"), node.get("in")
            if not isinstance(name, str) or not isinstance(place, str):
                raise self._error("parameter needs a string 'name' and 'in'")
            if place == "header":  # HTTP header names are case-insensitive.
                name = name.lower()
            required = self.flag(node, "required") or place == "path"
            result[f"{place}:{name}"] = _Parameter(
                required, self._schema_at(node, "schema"), self.content(node)
            )
        return result

    def request_body(self, operation: Mapping) -> Mapping | None:
        """Return the operation's request body, if it declares one."""
        body = operation.get("requestBody")
        return None if body is None else self._object(body, "'requestBody'")

    def responses(self, operation: Mapping) -> dict[str, Mapping]:
        """Map each response status code to its response."""
        result: dict[str, Mapping] = {}
        for code, response in self._child(operation, "responses").items():
            status = str(code)  # YAML loaders return unquoted codes as integers.
            if status.startswith("x-"):
                continue
            if not _STATUS.fullmatch(status):
                raise self._error(f"invalid response status code {code!r}")
            if status in result:
                raise self._error(f"duplicate response status code {status!r}")
            result[status] = self._object(response, f"response {status!r}")
        return result

    def content(self, node: Mapping) -> dict[str, _View]:
        """Map each media type under ``content`` to its schema."""
        return {
            str(media): self._schema_at(self._object(entry, f"media type {media!r}"), "schema")
            for media, entry in self._child(node, "content").items()
        }

    def _schema_at(self, node: Mapping, key: str) -> _View:
        value = node.get(key)
        return () if value is None else self._schema(value)

    def _schema(self, node: object, active: tuple[int, ...] = ()) -> _View:
        """Expand ``$ref`` and ``allOf`` of a schema into a view."""
        if isinstance(node, bool):
            return () if node else (_NEVER,)
        if not isinstance(node, Mapping):
            raise self._error(f"schema must be an object or boolean, got {node!r}")
        if id(node) in active:
            raise self._error("schema includes itself through $ref or allOf")
        active = (*active, id(node))
        views: list[_View] = []
        if "$ref" in node:
            target = self._schema(self._pointer(node["$ref"]), active)
            if self._ref_hides_siblings:
                return target
            views.append(target)
        views.extend(self._schema(member, active) for member in self._array(node, "allOf"))
        return _merge([*views, (node,)])

    def types(self, view: _View) -> frozenset[str] | None:
        """Return the JSON types a schema accepts, ``None`` for any."""
        result: frozenset[str] | None = None
        for part in view:
            types = self._part_types(part)
            if result is None:
                result = types
            elif types is not None:
                result = frozenset(
                    {name for name in result if _covers(types, frozenset({name}))}
                    | {name for name in types if _covers(result, frozenset({name}))}
                )
        return result

    def _part_types(self, part: Mapping) -> frozenset[str] | None:
        declared = part.get("type")
        if declared is None:
            if any(key in part for key in ("properties", "required", "additionalProperties")):
                return frozenset({"object"})
            return frozenset({"array"}) if "items" in part else None
        names = [declared] if isinstance(declared, str) else declared
        if not isinstance(names, list) or not all(
            isinstance(name, str) and name in _JSON_TYPES for name in names
        ):
            raise self._error(f"invalid schema type {declared!r}")
        nullable = {"null"} if self.flag(part, "nullable") else set()
        return frozenset(names) | nullable

    def enum(self, view: _View) -> frozenset[str] | None:
        """Return the canonical values a schema allows, ``None`` for any."""
        result: frozenset[str] | None = None
        for part in view:
            allowed: list[list] = []
            if part.get("enum") is not None:
                allowed.append(self._array(part, "enum"))
            if "const" in part:
                allowed.append([part["const"]])
            for values in allowed:
                keys = frozenset(_canonical(value) for value in values)
                result = keys if result is None else result & keys
        return result

    def fields(self, view: _View, hidden: str) -> tuple[dict[str, _View], set[str]]:
        """Return a schema's properties and the names of the required ones.

        Properties flagged with the ``hidden`` keyword (``readOnly`` or
        ``writeOnly``) are left out of both.
        """
        declared: dict[str, list[_View]] = {}
        required: set[str] = set()
        for part in view:
            for name, schema in self._child(part, "properties").items():
                if not isinstance(name, str):
                    raise self._error(f"property name {name!r} must be a string")
                declared.setdefault(name, []).append(self._schema(schema))
            for name in self._array(part, "required"):
                if not isinstance(name, str):
                    raise self._error(f"required property {name!r} must be a string")
                required.add(name)
        fields = {name: _merge(views) for name, views in declared.items()}
        fields.update({name: () for name in required if name not in fields})
        dropped = {
            name
            for name, schema in fields.items()
            if any(self.flag(part, hidden) for part in schema)
        }
        visible = {name: schema for name, schema in fields.items() if name not in dropped}
        return visible, required - dropped

    def subschema(self, view: _View, key: str) -> _View:
        """Return the merged schema under ``key``, such as ``items``."""
        return _merge(self._schema_at(part, key) for part in view)

    def is_closed(self, view: _View) -> bool:
        """Tell whether a schema forbids undeclared properties."""
        return any(part.get("additionalProperties") is False for part in view)

    def variants(self, view: _View, keyword: str) -> dict[str, _View]:
        """Map each ``oneOf``/``anyOf`` variant to its schema.

        Variants are identified by their ``$ref`` or, when inline, by their
        position among the inline ones.
        """
        result: dict[str, _View] = {}
        inline = 0
        for part in view:
            for variant in self._array(part, keyword):
                if isinstance(variant, Mapping) and "$ref" in variant:
                    key = str(variant["$ref"])
                else:
                    key = str(inline)
                    inline += 1
                result[key] = self._schema(variant)
        return result


class _Comparison:
    """Collects the changes between a base and a candidate document."""

    def __init__(self, base: _Document, candidate: _Document) -> None:
        self._base = base
        self._candidate = candidate
        self._changes: list[ApiChange] = []
        self._nodes: dict[_NodeKey, _Node] = {}
        self._recursive: dict[_NodeKey, bool] = {}

    def run(self) -> OpenApiDiff:
        """Compare the two documents."""
        old_paths, new_paths = self._base.paths(), self._candidate.paths()
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self._add(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self._add(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self._path_item(path, old_paths[path], new_paths[path])
        changes = tuple(
            sorted(
                self._changes,
                key=lambda c: (c.path, c.method, c.location, c.kind, c.message),
            )
        )
        return OpenApiDiff(changes, any(change.breaking for change in changes))

    def _add(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self._changes.append(ApiChange(path, method, location, kind, breaking, message))

    def _path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        old, new = self._base.operations(old_item), self._candidate.operations(new_item)
        for method in sorted(old.keys() | new.keys()):
            route = f"{method.upper()} {path}"
            if method not in new:
                self._add(
                    path, method, "", "operation_removed", True, f"operation {route} was removed"
                )
            elif method not in old:
                self._add(
                    path, method, "", "operation_added", False, f"operation {route} was added"
                )
            else:
                self._parameters(
                    path,
                    method,
                    self._base.parameters(old_item, old[method]),
                    self._candidate.parameters(new_item, new[method]),
                )
                self._request_body(path, method, old[method], new[method])
                self._responses(path, method, old[method], new[method])

    def _parameters(
        self, path: str, method: str, old: dict[str, _Parameter], new: dict[str, _Parameter]
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            location = f"parameters[{key}]"
            before, after = old.get(key), new.get(key)
            if after is None:
                self._add(
                    path, method, location, "parameter_removed", False,
                    f"parameter {key} was removed",
                )
            elif before is None:
                word = "required" if after.required else "optional"
                self._add(
                    path, method, location, f"{word}_parameter_added", after.required,
                    f"{word} parameter {key} was added",
                )
            else:
                if before.required != after.required:
                    word = "required" if after.required else "optional"
                    self._add(
                        path, method, location, f"parameter_became_{word}", after.required,
                        f"parameter {key} became {word}",
                    )
                self._schema(path, method, location, before.schema, after.schema, True)
                self._content(path, method, location, before.content, after.content, True)

    def _request_body(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        before, after = self._base.request_body(old), self._candidate.request_body(new)
        location = "requestBody"
        required = after is not None and self._candidate.flag(after, "required")
        word = "required" if required else "optional"
        if before is None:
            if after is not None:
                self._add(
                    path, method, location, f"{word}_request_body_added", required,
                    f"{word} request body was added",
                )
            return
        if after is None:
            self._add(
                path, method, location, "request_body_removed", True, "request body was removed"
            )
            return
        if self._base.flag(before, "required") != required:
            self._add(
                path, method, location, f"request_body_became_{word}", required,
                f"request body became {word}",
            )
        self._content(
            path, method, location,
            self._base.content(before), self._candidate.content(after), True,
        )

    def _responses(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        before, after = self._base.responses(old), self._candidate.responses(new)
        for status in sorted(before.keys() | after.keys()):
            location = f"responses[{status}]"
            if status not in after:
                self._add(
                    path, method, location, "response_status_removed", True,
                    f"response status {status} was removed",
                )
            elif status not in before:
                self._add(
                    path, method, location, "response_status_added", False,
                    f"response status {status} was added",
                )
            else:
                self._content(
                    path, method, location,
                    self._base.content(before[status]),
                    self._candidate.content(after[status]),
                    False,
                )

    def _content(
        self,
        path: str,
        method: str,
        location: str,
        old: dict[str, _View],
        new: dict[str, _View],
        in_request: bool,
    ) -> None:
        for media in sorted(old.keys() | new.keys()):
            place = f"{location}[{media}]"
            if media not in new:
                self._add(
                    path, method, place, "media_type_removed", True,
                    f"media type {media} was removed",
                )
            elif media not in old:
                self._add(
                    path, method, place, "media_type_added", False,
                    f"media type {media} was added",
                )
            else:
                self._schema(path, method, place, old[media], new[media], in_request)

    def _schema(
        self, path: str, method: str, root: str, old: _View, new: _View, in_request: bool
    ) -> None:
        """Report all differences between two schemas, breadth first.

        Recursive pairs are expanded once, which bounds the walk.
        """
        queue: deque[tuple[str, _View, _View]] = deque([(root, old, new)])
        expanded: set[_NodeKey] = set()
        while queue:
            location, before, after = queue.popleft()
            key = self._key(before, after, in_request)
            if key in expanded:
                continue
            node = self._node(before, after, in_request)
            if self._is_recursive(key, node, in_request):
                expanded.add(key)
            for item in node.findings:
                self._add(
                    path, method, location + item.suffix, item.kind, item.breaking, item.message
                )
            queue.extend((location + suffix, b, a) for suffix, b, a in node.children)

    @staticmethod
    def _key(old: _View, new: _View, in_request: bool) -> _NodeKey:
        # Views only hold objects owned by the documents, so ids stay unique.
        return in_request, tuple(map(id, old)), tuple(map(id, new))

    def _node(self, old: _View, new: _View, in_request: bool) -> _Node:
        """Return the memoised comparison of one pair of schemas."""
        key = self._key(old, new, in_request)
        if key not in self._nodes:
            self._nodes[key] = self._compare(old, new, in_request)
        return self._nodes[key]

    def _is_recursive(self, key: _NodeKey, node: _Node, in_request: bool) -> bool:
        """Tell whether a pair of schemas contains itself."""
        if key not in self._recursive:
            seen: set[_NodeKey] = set()
            stack = [node]
            while stack and key not in seen:
                for _, old, new in stack.pop().children:
                    child = self._key(old, new, in_request)
                    if child not in seen:
                        seen.add(child)
                        stack.append(self._node(old, new, in_request))
            self._recursive[key] = key in seen
        return self._recursive[key]

    def _compare(self, old: _View, new: _View, in_request: bool) -> _Node:
        """Compare two schemas, leaving their subschemas as children."""
        findings: list[_Finding] = []
        children: list[tuple[str, _View, _View]] = []
        old_types, new_types = self._base.types(old), self._candidate.types(new)
        narrowed = not _covers(new_types, old_types)
        widened = not _covers(old_types, new_types)
        if narrowed or widened:
            findings.append(
                _Finding(
                    "", "type_changed", narrowed if in_request else widened,
                    f"type changed from {_describe(old_types)} to {_describe(new_types)}",
                )
            )
        self._compare_enum(old, new, in_request, findings)
        for keyword in ("oneOf", "anyOf"):
            self._compare_variants(keyword, old, new, in_request, findings, children)
        shared = (old_types or frozenset()) & (new_types or frozenset())
        if "object" in shared:
            self._compare_object(old, new, in_request, findings, children)
        if "array" in shared:
            children.append(
                (
                    "[]",
                    self._base.subschema(old, "items"),
                    self._candidate.subschema(new, "items"),
                )
            )
        return _Node(tuple(findings), tuple(children))

    def _compare_enum(
        self, old: _View, new: _View, in_request: bool, findings: list[_Finding]
    ) -> None:
        before, after = self._base.enum(old), self._candidate.enum(new)
        if after is not None and (before is None or before - after):
            detail = (
                f"restricted to {', '.join(sorted(after))}"
                if before is None
                else f"lost {', '.join(sorted(before - after))}"
            )
            findings.append(_Finding("", "enum_narrowed", True, f"allowed values {detail}"))
        if before is not None and (after is None or after - before):
            detail = (
                "are no longer restricted"
                if after is None
                else f"gained {', '.join(sorted(after - before))}"
            )
            findings.append(
                _Finding("", "enum_widened", not in_request, f"allowed values {detail}")
            )

    def _compare_variants(
        self,
        keyword: str,
        old: _View,
        new: _View,
        in_request: bool,
        findings: list[_Finding],
        children: list[tuple[str, _View, _View]],
    ) -> None:
        before = self._base.variants(old, keyword)
        after = self._candidate.variants(new, keyword)
        if bool(before) != bool(after):
            word = "added" if after else "removed"
            findings.append(
                _Finding("", "composition_changed", True, f"{keyword} was {word}")
            )
            return
        for key in sorted(before.keys() | after.keys()):
            suffix = f"<{keyword} {key}>"
            if key not in after:
                findings.append(
                    _Finding(
                        suffix, "variant_removed", in_request, f"{keyword} variant was removed"
                    )
                )
            elif key not in before:
                findings.append(
                    _Finding(
                        suffix, "variant_added", not in_request, f"{keyword} variant was added"
                    )
                )
            else:
                children.append((suffix, before[key], after[key]))

    def _compare_object(
        self,
        old: _View,
        new: _View,
        in_request: bool,
        findings: list[_Finding],
        children: list[tuple[str, _View, _View]],
    ) -> None:
        hidden = "readOnly" if in_request else "writeOnly"
        before, old_required = self._base.fields(old, hidden)
        after, new_required = self._candidate.fields(new, hidden)
        old_closed, new_closed = self._base.is_closed(old), self._candidate.is_closed(new)
        for name in sorted(before.keys() | after.keys()):
            suffix = _segment(name)
            required = name in new_required
            word = "required" if required else "optional"
            if name not in after:
                findings.append(
                    _Finding(
                        suffix, "property_removed", new_closed or not in_request,
                        f"property {name!r} was removed",
                    )
                )
            elif name not in before:
                findings.append(
                    _Finding(
                        suffix, f"{word}_property_added", in_request and required,
                        f"{word} property {name!r} was added",
                    )
                )
            else:
                if (name in old_required) != required:
                    findings.append(
                        _Finding(
                            suffix, f"property_became_{word}", in_request == required,
                            f"property {name!r} became {word}",
                        )
                    )
                children.append((suffix, before[name], after[name]))
        if old_closed != new_closed:
            word = "forbidden" if new_closed else "allowed"
            findings.append(
                _Finding(
                    "", f"additional_properties_{word}", in_request and new_closed,
                    f"additional properties are now {word}",
                )
            )
        elif not new_closed:
            children.append(
                (
                    "{*}",
                    self._base.subschema(old, "additionalProperties"),
                    self._candidate.subschema(new, "additionalProperties"),
                )
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare two OpenAPI 3.x documents.

    Args:
        base: The published document, as returned by :func:`json.loads`.
        candidate: The document proposed to replace it.

    Returns:
        Every change, sorted by path, method, location and kind, and whether
        any of them is breaking.  The inputs are not modified, and the order
        of their keys does not affect the result.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document is not OpenAPI 3.x, a compared part of it
            is malformed, or a ``$ref`` is remote, unresolved or circular.
    """
    return _Comparison(_Document(base, "base"), _Document(candidate, "candidate")).run()
