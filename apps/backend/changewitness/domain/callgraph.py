"""
callgraph.py - 用 Python 自带的 ast 给一个包建调用图(call graph), 每条边标注可信程度

三类标注(北极星产品的"证据和可信程度"):
- confirmed(静态分析能确认): 直接调用模块里的函数 / 导入的函数, self.方法() 和 super().方法() 沿类继承找到定义, 类名.方法()
- inferred(只能推测): 接收者类型不知道(obj.method()), 按参数类型注解或方法名在项目里找候选; 候选可能不止一个
- unresolved(无法解析的动态调用): 调用一个变量 / 参数(回调、hook)、调用某个调用的结果、self 上项目里没有定义的属性(运行时设置的, 或继承自标准库)
调用标准库和第三方库(list.append、typing.cast)不算边。
"""

import ast
import builtins
from dataclasses import dataclass, field
from pathlib import Path

CONFIRMED, INFERRED, UNRESOLVED = "confirmed", "inferred", "unresolved"
_BUILTINS = frozenset(dir(builtins))


@dataclass
class Definition:
    qualname: str  # httpx._client.Client.send
    module: str
    name: str
    cls: str | None  # qualname of the owning class, None for module-level functions
    path: str
    lineno: int
    end_lineno: int
    source: str
    node: ast.AST = field(repr=False)
    # a function defined inside another one (a FastAPI route inside create_app, a callback): the outer definition
    parent: str | None = None


@dataclass
class Edge:
    caller: str
    label: str
    callees: list[
        str
    ]  # one for confirmed, candidates for inferred, empty for unresolved
    expr: str  # the called expression, e.g. "self._transport.handle_request"
    lineno: int
    reason: str


@dataclass
class ClassInfo:
    qualname: str
    module: str
    base_names: list[str]
    methods: dict[str, str] = field(default_factory=dict)  # name -> qualname
    bases: list[str] = field(default_factory=list)  # resolved project base classes


class CallGraph:
    def __init__(
        self,
        package_dir: Path,
        extra_dirs: tuple[Path, ...] = (),
        infer_locals: tuple[str, ...] = (),
    ):
        """extra_dirs (19f): more packages under the same parent, e.g. the repository's tests/ next to httpx/.
        Their code is parsed like the package's, so a test function's calls into the package become edges.
        infer_locals (19f): top-level packages whose local variables get a type from a constructor call."""
        self.package_dir = package_dir
        self.extra_dirs = tuple(extra_dirs)
        self.infer_locals = tuple(infer_locals)
        self.defs: dict[str, Definition] = {}
        self.classes: dict[str, ClassInfo] = {}
        self.module_funcs: dict[
            str, dict[str, str]
        ] = {}  # module -> name -> qualname (functions and classes)
        self.imports: dict[str, dict[str, str]] = {}  # module -> alias -> dotted target
        self.modules: set[str] = set()
        self.methods_by_name: dict[str, list[str]] = {}
        self.edges: list[Edge] = []
        self.star_imports: dict[
            str, list[str]
        ] = {}  # module -> modules it star-imports
        self.exports: dict[str, set[str]] = {}  # module -> its __all__
        self.local_funcs: dict[
            str, dict[str, str]
        ] = {}  # definition -> inner function name -> qualname
        self._load()
        for info in self.classes.values():
            info.bases = [
                b
                for b in (self.resolve(info.module, n) for n in info.base_names)
                if b in self.classes
            ]
        for d in self.defs.values():
            self._collect_calls(d)

    # ---------- loading ----------
    def _module_name(self, path: Path) -> str:
        parts = list(path.relative_to(self.package_dir.parent).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        return ".".join(parts)

    def _load(self):
        files = sorted(
            p for d in (self.package_dir, *self.extra_dirs) for p in d.rglob("*.py")
        )
        self.modules = {self._module_name(p) for p in files}
        for path in files:
            module = self._module_name(path)
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            lines = source.splitlines()
            self.imports[module] = self._imports(module, path, tree)
            scope = self.module_funcs.setdefault(module, {})
            rel = str(path.relative_to(self.package_dir.parent))
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    q = f"{module}.{node.name}"
                    scope[node.name] = q
                    self._add_def(q, module, node, None, rel, lines)
                elif isinstance(node, ast.ClassDef):
                    cq = f"{module}.{node.name}"
                    scope[node.name] = cq
                    info = ClassInfo(cq, module, [ast.unparse(b) for b in node.bases])
                    self.classes[cq] = info
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            q = f"{cq}.{item.name}"
                            info.methods.setdefault(item.name, q)
                            self._add_def(q, module, item, cq, rel, lines)
                            self.methods_by_name.setdefault(item.name, []).append(q)

    def _add_def(self, qualname, module, node, cls, rel, lines, parent=None):
        if (
            qualname in self.defs
        ):  # property setter with the same name: keep the first, merge the source
            return
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        self.defs[qualname] = Definition(
            qualname,
            module,
            node.name,
            cls,
            rel,
            start,
            node.end_lineno,
            "\n".join(lines[start - 1 : node.end_lineno]),
            node,
            parent,
        )
        # functions defined inside this one become definitions of their own, so their calls are not credited to
        # the outer function (19g: every route inside create_app made create_app "affected" by anything a route used)
        for inner in _direct_nested(node):
            q = f"{qualname}.{inner.name}"
            if (
                q in self.defs
            ):  # two inner functions with the same name (if / else branches)
                q = f"{q}@{inner.lineno}"
            self.local_funcs.setdefault(qualname, {}).setdefault(inner.name, q)
            self._add_def(q, module, inner, cls, rel, lines, parent=qualname)

    def _imports(self, module, path, tree) -> dict[str, str]:
        package = module if path.name == "__init__.py" else module.rsplit(".", 1)[0]
        table = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
            ):
                try:
                    self.exports[module] = set(ast.literal_eval(node.value))
                except ValueError:
                    pass
            if isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = package.split(".")
                    parts = parts[: len(parts) - (node.level - 1)]
                    base = ".".join(parts + ([node.module] if node.module else []))
                if node.names[0].name == "*":
                    # 19f: `from ._api import *` (httpx/__init__.py) re-exports the names in _api's __all__
                    self.star_imports.setdefault(module, []).append(base)
                    continue
                for a in node.names:
                    table[a.asname or a.name] = f"{base}.{a.name}"
            elif isinstance(node, ast.Import):
                for a in node.names:
                    table[a.asname or a.name.split(".")[0]] = (
                        a.name if a.asname else a.name.split(".")[0]
                    )
        return table

    # ---------- resolution ----------
    def resolve(self, module: str, dotted: str, depth: int = 0) -> str | None:
        """Project qualname for a name used in `module` (follows imports and re-exports), else None."""
        if depth > 5:
            return None
        head, _, rest = dotted.partition(".")
        target = self.module_funcs.get(module, {}).get(head) or self.imports.get(
            module, {}
        ).get(head)
        if target is None:
            for base in self.star_imports.get(module, ()):
                if base in self.modules and head in self.exports.get(base, {head}):
                    found = self.resolve(base, dotted, depth + 1)
                    if found:
                        return found
            return None
        full = f"{target}.{rest}" if rest else target
        return self._canonical(full, depth)

    def _canonical(self, full: str, depth: int) -> str | None:
        if full in self.defs or full in self.classes or full in self.modules:
            return full
        module, _, name = full.rpartition(".")
        if (
            module in self.modules
        ):  # re-export, e.g. httpx.Client -> httpx._client.Client
            return self.resolve(module, name, depth + 1)
        if module and module.rpartition(".")[0] in self.modules:
            owner = self._canonical(module, depth + 1)
            if owner in self.classes:
                return self.lookup_method(owner, name)
        return None

    def lookup_method(self, cls: str, name: str) -> str | None:
        """Method resolution along project base classes (depth-first, like a simple MRO)."""
        seen, stack = set(), [cls]
        while stack:
            current = stack.pop(0)
            if current in seen or current not in self.classes:
                continue
            seen.add(current)
            info = self.classes[current]
            if name in info.methods:
                return info.methods[name]
            stack.extend(info.bases)
        return None

    def _local_function(self, d: Definition, name: str) -> str | None:
        """An inner function visible from d: defined in d itself or in a function enclosing it."""
        current: str | None = d.qualname
        while current is not None:
            q = self.local_funcs.get(current, {}).get(name)
            if q:
                return q
            current = self.defs[current].parent
        return None

    def _constructor(self, cls: str) -> str:
        return self.lookup_method(cls, "__init__") or cls

    # ---------- call collection ----------
    def _annotations(self, d: Definition) -> dict[str, str]:
        """Parameter name -> project class, from type hints like `request: Request` or `url: URL | str`."""
        hints = {}
        args = d.node.args
        for a in args.args + args.kwonlyargs + args.posonlyargs:
            if a.annotation is None:
                continue
            for n in ast.walk(a.annotation):
                if isinstance(n, (ast.Name, ast.Attribute)):
                    q = self.resolve(d.module, ast.unparse(n))
                    if q in self.classes:
                        hints[a.arg] = q
                        break
        return hints

    def _collect_calls(self, d: Definition):
        hints = self._annotations(d)
        params = {a.arg for a in d.node.args.args + d.node.args.kwonlyargs}
        local = (
            self._local_types(d) if d.module.split(".")[0] in self.infer_locals else {}
        )
        for node in _own_nodes(d.node):
            if isinstance(node, ast.Call):
                edge = self._classify(d, node, hints, params, local)
                if edge:
                    self.edges.append(edge)
        if d.parent is not None:
            self._defined_in(d)

    def _defined_in(self, d: Definition):
        """The outer function defines the inner one; if it never calls it by name, it passes it on (a callback, a
        route registered with a decorator). That is a dependency but not a call: inferred, so "confirmed" impact does
        not climb from a route to the factory that registers it. In test code it counts as confirmed: a helper defined
        inside a test exists for that test (MockTransport handlers), and test reachability needs it."""
        called = any(
            e.caller == d.parent and d.qualname in e.callees and e.label == CONFIRMED
            for e in self.edges
        )
        if called:
            return
        outer = self.defs[d.parent]
        label = (
            CONFIRMED if outer.module.split(".")[0] in self.infer_locals else INFERRED
        )
        self.edges.append(
            Edge(
                d.parent,
                label,
                [d.qualname],
                f"def {d.name}",
                d.lineno,
                "inner function defined here, used as a callback or registered (not called by name)",
            )
        )

    def _local_types(self, d: Definition) -> dict[str, str]:
        """19f: `client = httpx.Client(...)` / `with httpx.Client() as client:` -> client is a Client, when the name
        is bound exactly once in the function. Only for the packages in infer_locals (the tests): the package's own
        graph stays exactly as the evaluated product uses it."""
        bound: dict[str, list[ast.AST]] = {}
        for node in ast.walk(d.node):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        bound.setdefault(t.id, []).append(node.value)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if isinstance(item.optional_vars, ast.Name):
                        bound.setdefault(item.optional_vars.id, []).append(
                            item.context_expr
                        )
            elif isinstance(
                node, (ast.For, ast.AsyncFor, ast.AugAssign, ast.AnnAssign)
            ):
                target = node.target
                if isinstance(target, ast.Name):
                    bound.setdefault(target.id, []).append(None)
        types = {}
        for name, values in bound.items():
            if len(values) == 1 and isinstance(values[0], ast.Call):
                q = self.resolve(d.module, ast.unparse(values[0].func))
                if q in self.classes:
                    types[name] = q
        return types

    def _edge(self, d, call, label, callees, reason):
        return Edge(
            d.qualname, label, callees, ast.unparse(call.func), call.lineno, reason
        )

    def _classify(self, d, call, hints, params, local=None) -> Edge | None:
        func = call.func
        if isinstance(func, ast.Name):
            inner = self._local_function(d, func.id)
            if inner:
                return self._edge(d, call, CONFIRMED, [inner], "inner function")
            q = self.resolve(d.module, func.id)
            if q in self.classes:
                return self._edge(
                    d, call, CONFIRMED, [self._constructor(q)], "class constructor"
                )
            if q in self.defs:
                return self._edge(d, call, CONFIRMED, [q], "module function / import")
            if func.id in _BUILTINS or func.id in self.imports.get(d.module, {}):
                return None  # builtin or external import
            why = (
                "callable passed in as a parameter"
                if func.id in params
                else "local variable holding a callable"
            )
            return self._edge(d, call, UNRESOLVED, [], why)
        if isinstance(func, ast.Attribute):
            value, attr = func.value, func.attr
            if (
                isinstance(value, ast.Call)
                and ast.unparse(value.func) == "super"
                and d.cls
            ):
                for base in self.classes[d.cls].bases:
                    q = self.lookup_method(base, attr)
                    if q:
                        return self._edge(
                            d, call, CONFIRMED, [q], "super() along base classes"
                        )
                return None
            if isinstance(value, ast.Name) and value.id in ("self", "cls") and d.cls:
                q = self.lookup_method(d.cls, attr)
                if q:
                    return self._edge(
                        d, call, CONFIRMED, [q], "self method along base classes"
                    )
                return self._edge(
                    d,
                    call,
                    UNRESOLVED,
                    [],
                    "self attribute not defined in project classes (set at runtime or from a stdlib base)",
                )
            if isinstance(value, ast.Name):
                q = self.resolve(d.module, f"{value.id}.{attr}")
                if q in self.defs:
                    return self._edge(
                        d, call, CONFIRMED, [q], "module or class attribute"
                    )
                if q in self.classes:
                    return self._edge(
                        d,
                        call,
                        CONFIRMED,
                        [self._constructor(q)],
                        "class constructor via module",
                    )
                if local and value.id in local:
                    q = self.lookup_method(local[value.id], attr)
                    if q:
                        return self._edge(
                            d,
                            call,
                            CONFIRMED,
                            [q],
                            f"local variable bound once to {local[value.id].rsplit('.', 1)[1]}()",
                        )
                if value.id in hints:
                    q = self.lookup_method(hints[value.id], attr)
                    if q:
                        return self._edge(
                            d,
                            call,
                            INFERRED,
                            [q],
                            f"type hint {hints[value.id].rsplit('.', 1)[1]}",
                        )
                if (
                    value.id in self.imports.get(d.module, {})
                    and self.resolve(d.module, value.id) is None
                ):
                    return None  # attribute of an external module, e.g. typing.cast
            candidates = self.methods_by_name.get(attr, [])
            if not candidates:
                return None  # e.g. list.append, str.encode: not a project method
            return self._edge(
                d,
                call,
                INFERRED,
                sorted(candidates),
                "method name match, receiver type unknown",
            )
        return self._edge(
            d, call, UNRESOLVED, [], f"calls a {type(func).__name__} expression"
        )

    # ---------- queries ----------
    def callers(
        self, qualname: str, labels=(CONFIRMED, INFERRED)
    ) -> dict[str, list[Edge]]:
        result: dict[str, list[Edge]] = {}
        for e in self.edges:
            if e.label in labels and qualname in e.callees and e.caller != qualname:
                result.setdefault(e.caller, []).append(e)
        return result

    def callees(self, qualname: str) -> list[Edge]:
        return [e for e in self.edges if e.caller == qualname]

    def impact(
        self, qualname: str, depth: int = 2, labels=(CONFIRMED,)
    ) -> dict[str, int]:
        """Transitive callers up to `depth` hops: qualname -> hop count."""
        found, frontier = {}, [qualname]
        for hop in range(1, depth + 1):
            nxt = []
            for target in frontier:
                for caller in self.callers(target, labels):
                    if caller not in found and caller != qualname:
                        found[caller] = hop
                        nxt.append(caller)
            frontier = nxt
        return found


_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _direct_nested(node: ast.AST):
    """Function definitions inside node's body, not inside a deeper function (methods of a class defined in the
    function count as its inner functions)."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        child = stack.pop()
        if isinstance(child, _FUNCS):
            yield child
        else:
            stack.extend(ast.iter_child_nodes(child))


def own_lines(d: "Definition") -> set[int]:
    """Lines of d's body that are not inside one of its inner functions (the def line runs at import time)."""
    lines = set(range(d.node.body[0].lineno, d.end_lineno + 1))
    for inner in _direct_nested(d.node):
        start = min([inner.lineno] + [x.lineno for x in inner.decorator_list])
        lines -= set(range(start, inner.end_lineno + 1))
    return lines


def _own_nodes(node: ast.AST):
    """ast.walk(node) without descending into inner function definitions (their code is their own)."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        child = stack.pop()
        if isinstance(child, _FUNCS):
            continue
        yield child
        stack.extend(ast.iter_child_nodes(child))
