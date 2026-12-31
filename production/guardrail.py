"""Static safety check for scene programs (build.py).

A scene program is a sandboxed description of how to build one scene. It may
import only a small, known set of modules and must not reach for the operating
system, the filesystem for writing, or any dynamic-execution escape hatch.

`check(path)` parses the file with `ast` (it never imports or runs the code) and
returns a list of human-readable findings. An empty list means the program is
allowed. `production.run` refuses to build when the list is non-empty.
"""
from __future__ import annotations

import ast
from pathlib import Path

# Modules a scene program is allowed to import.
ALLOWED_IMPORTS = frozenset(
    {"bpy", "mathutils", "math", "random", "numpy", "json", "bmesh",
     "production.kit", "production.street_kit"}
)

# Names that must never appear as a called builtin or be imported.
BANNED_NAMES = frozenset({"__import__", "importlib", "eval", "exec", "compile"})

# Attribute roots that reach the operating system.
BANNED_ATTR_ROOTS = frozenset({"os", "sys", "subprocess"})

# numpy functions that write files.
NUMPY_FILE_WRITERS = frozenset({"save", "savez", "savez_compressed", "tofile", "memmap", "fromfile"})


def _is_allowed_import(name: str) -> bool:
    """True if `name` is one of the allowed modules or a submodule of one."""
    for allowed in ALLOWED_IMPORTS:
        if name == allowed or name.startswith(allowed + "."):
            return True
    return False


def _attr_chain(node: ast.AST) -> list[str] | None:
    """Return the dotted name chain for an attribute/name expression, else None.

    e.g. `bpy.ops.wm.read_factory_settings` -> ["bpy", "ops", "wm", "read_factory_settings"].
    """
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


class _Checker(ast.NodeVisitor):
    def __init__(self) -> None:
        self.findings: list[str] = []

    def _at(self, node: ast.AST) -> str:
        return f"line {getattr(node, 'lineno', '?')}"

    def add(self, node: ast.AST, msg: str) -> None:
        self.findings.append(f"{self._at(node)}: {msg}")

    # --- imports ---
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if not _is_allowed_import(alias.name):
                self.add(node, f"disallowed import '{alias.name}'")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:  # relative import
            self.add(node, "relative import is not allowed")
        else:
            mod = node.module or ""
            if not _is_allowed_import(mod):
                self.add(node, f"disallowed import from '{mod}'")
        self.generic_visit(node)

    # --- attribute access ---
    def visit_Attribute(self, node: ast.Attribute) -> None:
        # dunder attribute access (e.g. obj.__class__, foo.__globals__)
        if node.attr.startswith("__") and node.attr.endswith("__"):
            self.add(node, f"dunder attribute access '.{node.attr}'")
        chain = _attr_chain(node)
        if chain:
            self._check_chain(node, chain)
        self.generic_visit(node)

    def _check_chain(self, node: ast.AST, chain: list[str]) -> None:
        root = chain[0]
        if root in BANNED_ATTR_ROOTS:
            self.add(node, f"access to '{root}' is not allowed")
            return
        if root == "bpy":
            self._check_bpy(node, chain)

    def _check_bpy(self, node: ast.AST, chain: list[str]) -> None:
        # bpy.app.handlers
        if chain[1:3] == ["app", "handlers"]:
            self.add(node, "bpy.app.handlers is not allowed")
        # bpy.data.texts
        if chain[1:3] == ["data", "texts"]:
            self.add(node, "bpy.data.texts is not allowed")
        # bpy.utils.execfile
        if chain[1:3] == ["utils", "execfile"]:
            self.add(node, "bpy.utils.execfile is not allowed")
        # bpy.ops.script.*
        if chain[1:3] == ["ops", "script"]:
            self.add(node, "bpy.ops.script.* is not allowed")
        # bpy.ops.wm.* except bpy.ops.wm (plain) -> any attribute under wm is banned
        if chain[1:3] == ["ops", "wm"] and len(chain) >= 4:
            self.add(node, f"bpy.ops.wm.{chain[3]} is not allowed")

    # --- calls ---
    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in BANNED_NAMES:
                self.add(node, f"call to '{func.id}' is not allowed")
            if func.id == "open":
                self._check_open(node)
            if func.id == "getattr":
                self._check_getattr(node)
        elif isinstance(func, ast.Attribute):
            chain = _attr_chain(func)
            if chain:
                # numpy file writers: np.save / numpy.save / <alias>.save ...
                if len(chain) >= 2 and chain[-1] in NUMPY_FILE_WRITERS and chain[0] in ("np", "numpy"):
                    self.add(node, f"numpy file writer '{'.'.join(chain)}' is not allowed")
                # importlib used as attribute call, e.g. importlib.import_module
                if chain[0] == "importlib":
                    self.add(node, "use of 'importlib' is not allowed")
        self.generic_visit(node)

    def _check_open(self, node: ast.Call) -> None:
        # open(path, mode) — reject any write/append/x/+ mode.
        mode = None
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            mode = node.args[1].value
        for kw in node.keywords:
            if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                mode = kw.value.value
        if isinstance(mode, str) and any(c in mode for c in ("w", "a", "x", "+")):
            self.add(node, f"open() for writing (mode '{mode}') is not allowed")

    def _check_getattr(self, node: ast.Call) -> None:
        # getattr(obj, "__something__") is a dunder escape hatch.
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            name = node.args[1].value
            if isinstance(name, str) and name.startswith("__") and name.endswith("__"):
                self.add(node, f"getattr with dunder string '{name}' is not allowed")


def check(path) -> list[str]:
    """Return a list of findings for the scene program at `path`.

    An empty list means the program passed the guardrail. Each finding is a
    short string prefixed with the source line number.
    """
    source = Path(path).read_text()
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"line {exc.lineno}: syntax error: {exc.msg}"]
    checker = _Checker()
    checker.visit(tree)
    return checker.findings
