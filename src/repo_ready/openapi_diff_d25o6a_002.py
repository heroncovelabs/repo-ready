"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks this subset of the spec:

* ``paths`` and their HTTP methods: a removed path or operation is breaking,
  an added one is not.
* operation parameters (path-level overridden by operation-level, keyed by
  ``in`` and ``name``): a new required parameter or one that became required
  is breaking; a new optional parameter or a removed parameter is not.
* request body schemas, per media type both documents declare: a new
  required field, a field that became required, a narrowed ``enum`` or a
  changed ``type`` is breaking; a new optional field, a removed field or a
  widened ``enum`` is not.  Parameter schemas follow the same rules.
* responses, per status code and shared media type: a removed status code,
  a removed property, a widened ``enum`` or a changed ``type`` is breaking;
  an added status code, an added property or a narrowed ``enum`` is not.

Schemas are compared recursively through ``properties`` and array ``items``,
and local ``$ref`` pointers are resolved.  Records are sorted by path,
method, location and kind, so the result depends only on the documents'
contents.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "DiffResult",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

# A change found below an operation: (location, kind, severity, message).
_Finding = tuple[str, str, str, str]


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` names the element inside the operation, such as
    ``parameter[query].limit``, ``request[application/json].address.zip``
    or ``response[200][application/json].items[].id``; it is ``""`` for
    path and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class DiffResult:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _list(node: object) -> list:
    return node if isinstance(node, list) else []


def _resolve(document: Mapping, node: object) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref followed."""
    ref = None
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
    return node, ref


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Map each effective parameter's ``(in, name)`` to its definition."""
    result: dict[tuple[str, str], Mapping] = {}
    for entry in [*_list(item.get("parameters")), *_list(operation.get("parameters"))]:
        parameter = _mapping(_resolve(document, entry)[0])
        name, location = parameter.get("name"), parameter.get("in")
        if isinstance(name, str) and isinstance(location, str):
            result[(location, name)] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _content(document: Mapping, owner: object) -> Mapping:
    """Return the ``content`` map of a request body or response object."""
    return _mapping(_mapping(_resolve(document, owner)[0]).get("content"))


def _diff_enum(base: object, candidate: object, location: str, request: bool) -> Iterator[_Finding]:
    """Report values the candidate no longer accepts (narrowed) or newly accepts (widened)."""
    if base is None and candidate is None:
        return
    narrowed_severity, widened_severity = (BREAKING, NON_BREAKING) if request else (NON_BREAKING, BREAKING)
    if candidate is not None:
        removed = [value for value in _list(base) if value not in candidate]
        if base is None or removed:
            detail = "now restricted to an enum" if base is None else f"no longer allows {removed!r}"
            yield location, "enum_narrowed", narrowed_severity, f"{location} {detail}"
    if base is not None:
        added = [value for value in _list(candidate) if value not in base]
        if candidate is None or added:
            detail = "is no longer restricted to an enum" if candidate is None else f"now allows {added!r}"
            yield location, "enum_widened", widened_severity, f"{location} {detail}"


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate

    def changes(self) -> Iterator[Change]:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                yield Change(path, "", "", "path_removed", BREAKING, f"path {path} was removed")
            elif path not in base_paths:
                yield Change(path, "", "", "path_added", NON_BREAKING, f"path {path} was added")
            else:
                yield from self._diff_path(path, _mapping(base_paths[path]), _mapping(candidate_paths[path]))

    def _diff_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> Iterator[Change]:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in base_item and method not in candidate_item:
                yield Change(path, method, "", "operation_removed", BREAKING, f"operation {route} was removed")
            elif method in candidate_item and method not in base_item:
                yield Change(path, method, "", "operation_added", NON_BREAKING, f"operation {route} was added")
            elif method in base_item:
                findings = self._diff_operation(
                    base_item, _mapping(base_item[method]), candidate_item, _mapping(candidate_item[method])
                )
                for location, kind, severity, message in findings:
                    yield Change(path, method, location, kind, severity, f"{route}: {message}")

    def _diff_operation(
        self, base_item: Mapping, base_op: Mapping, candidate_item: Mapping, candidate_op: Mapping
    ) -> Iterator[_Finding]:
        yield from self._diff_parameters(
            _parameters(self.base, base_item, base_op),
            _parameters(self.candidate, candidate_item, candidate_op),
        )

        base_content = _content(self.base, base_op.get("requestBody"))
        candidate_content = _content(self.candidate, candidate_op.get("requestBody"))
        for media in sorted(base_content.keys() & candidate_content.keys()):
            yield from self._diff_schema(
                _mapping(base_content[media]).get("schema"),
                _mapping(candidate_content[media]).get("schema"),
                f"request[{media}]",
                request=True,
            )

        base_responses = _mapping(base_op.get("responses"))
        candidate_responses = _mapping(candidate_op.get("responses"))
        for status in sorted(base_responses.keys() | candidate_responses.keys(), key=str):
            where = f"response[{status}]"
            if status not in candidate_responses:
                yield where, "response_status_removed", BREAKING, f"response {status} was removed"
            elif status not in base_responses:
                yield where, "response_status_added", NON_BREAKING, f"response {status} was added"
            else:
                base_media = _content(self.base, base_responses[status])
                candidate_media = _content(self.candidate, candidate_responses[status])
                for media in sorted(base_media.keys() & candidate_media.keys()):
                    yield from self._diff_schema(
                        _mapping(base_media[media]).get("schema"),
                        _mapping(candidate_media[media]).get("schema"),
                        f"{where}[{media}]",
                        request=False,
                    )

    def _diff_parameters(
        self, base: dict[tuple[str, str], Mapping], candidate: dict[tuple[str, str], Mapping]
    ) -> Iterator[_Finding]:
        for key in sorted(base.keys() | candidate.keys()):
            where = f"parameter[{key[0]}].{key[1]}"
            if key not in candidate:
                yield where, "parameter_removed", NON_BREAKING, f"{where} was removed"
            elif key not in base:
                if _is_required(candidate[key]):
                    yield where, "parameter_added", BREAKING, f"required {where} was added"
                else:
                    yield where, "parameter_added", NON_BREAKING, f"optional {where} was added"
            else:
                if _is_required(candidate[key]) and not _is_required(base[key]):
                    yield where, "parameter_became_required", BREAKING, f"{where} became required"
                yield from self._diff_schema(
                    base[key].get("schema"), candidate[key].get("schema"), where, request=True
                )

    def _diff_schema(
        self,
        base_schema: object,
        candidate_schema: object,
        location: str,
        request: bool,
        visiting: frozenset[tuple[str, str]] = frozenset(),
    ) -> Iterator[_Finding]:
        base_node, base_ref = _resolve(self.base, base_schema)
        candidate_node, candidate_ref = _resolve(self.candidate, candidate_schema)
        if base_ref is not None and candidate_ref is not None:
            # Recursive schemas: stop once this pair of definitions is already being compared.
            if (base_ref, candidate_ref) in visiting:
                return
            visiting = visiting | {(base_ref, candidate_ref)}
        base, candidate = _mapping(base_node), _mapping(candidate_node)

        base_type, candidate_type = base.get("type"), candidate.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            yield location, "type_changed", BREAKING, f"{location} type changed from {base_type!r} to {candidate_type!r}"
            return

        yield from _diff_enum(base.get("enum"), candidate.get("enum"), location, request)

        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(_list(base.get("required")))
        candidate_required = set(_list(candidate.get("required")))
        for name in sorted(base_properties.keys() | candidate_properties.keys()):
            field = f"{location}.{name}"
            if name not in candidate_properties:
                severity = NON_BREAKING if request else BREAKING
                yield field, "field_removed", severity, f"{field} was removed"
            elif name not in base_properties:
                if request and name in candidate_required:
                    yield field, "field_added", BREAKING, f"required {field} was added"
                else:
                    yield field, "field_added", NON_BREAKING, f"optional {field} was added"
            else:
                if request and name in candidate_required and name not in base_required:
                    yield field, "field_became_required", BREAKING, f"{field} became required"
                yield from self._diff_schema(
                    base_properties[name], candidate_properties[name], field, request, visiting
                )

        if "items" in base and "items" in candidate:
            yield from self._diff_schema(base["items"], candidate["items"], f"{location}[]", request, visiting)


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping (for example from ``json.load``).
        candidate: The proposed document.

    Returns:
        A :class:`DiffResult` whose changes are sorted by path, method,
        location and kind; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return DiffResult(tuple(sorted(_Differ(base, candidate).changes())))
